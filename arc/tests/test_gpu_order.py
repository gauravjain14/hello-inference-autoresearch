"""GPU order as a product feature (arc/gpu_lease.py): every caller posts a want with a class (launch/gate > lane > run >
low), FIFO within a class; a want is granted only if no live want ahead could use the free GPUs or reserves them; a dead
owner's want is ignored; a run holds its place between its own jobs without holding GPUs; every grant logs who was
ahead and why. Includes the cases tonight's watcher scripts handled by hand (saved_job --after, the bench lane's
ab_yield_to_gate, holding leases at code boundaries)."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time

import pytest

from arc import gpu_lease as G
from arc import lease_low


@pytest.fixture()
def log(tmp_path, monkeypatch):
    lg = tmp_path / "gpu_leases.jsonl"
    op = tmp_path / "operator.json"
    op.write_text(json.dumps({"gpu_cap": 8}))
    monkeypatch.setattr(G, "LOG", lg)
    monkeypatch.setattr(G, "OPERATOR", op)
    monkeypatch.setattr(lease_low, "POLL_S", 0.1)
    monkeypatch.setattr(lease_low, "GRACE_S", 0.0)
    return lg


T0 = time.time()


def stamp(ago_s: float = 0.0) -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S%z", time.localtime(time.time() - ago_s))


def line(lg, ago_s: float = 0.0, pid: int | None = None, **kw):
    with open(lg, "a") as fh:
        fh.write(json.dumps({"pid": pid or os.getpid(), "t": stamp(ago_s), **kw}) + "\n")


def records(lg):
    return [json.loads(x) for x in lg.read_text().splitlines() if x.strip()]


def held(lg, gpus):  # GPUs in use by someone else: 8 - gpus free
    line(lg, op="acquire", id="busy", gpus=gpus, label="lane-x-busy")


def asks(lg, id_, gpus, label, priority=None, ago_s=0.0, **kw):
    line(lg, ago_s=ago_s, op="want", id=id_, gpus=gpus, label=label, **({"priority": priority} if priority else {}), **kw)
    return {"id": id_, "gpus": gpus, "class": G.class_of({"label": label, "priority": priority, **kw}), **kw}


def test_fifo_within_a_class(log):
    held(log, 7)  # one GPU free
    a = asks(log, "a", 1, "lane-m-first")
    b = asks(log, "b", 1, "lane-m-second")
    assert G.decide(records(log), a)[0]
    ok, why = G.decide(records(log), b)
    assert not ok and why["blocking"][0]["label"] == "lane-m-first" and "earlier in its class" in why["blocking"][0]["why"]


def test_a_higher_class_goes_first_even_when_it_asked_later(log):
    held(log, 7)
    run = asks(log, "r", 1, "run-r1-engine")
    lane = asks(log, "l", 1, "lane-m-later")
    gate = asks(log, "g", 1, "lane-bench-fixed-inkling-c16")  # a launch load
    assert [G.class_of(x) for x in records(log)[1:]] == ["run", "lane", "launch"]
    assert G.decide(records(log), gate)[0]
    assert not G.decide(records(log), lane)[0] and not G.decide(records(log), run)[0]
    assert G.queue(records(log))[0]["label"] == "lane-bench-fixed-inkling-c16"


def test_a_large_waiter_lets_small_ones_backfill_until_it_reserves(log, monkeypatch):
    """Tonight: DeepSeek's 4-GPU profile job waited while 1-GPU jobs kept taking each GPU that freed."""
    held(log, 7)
    big = asks(log, "big", 4, "saved-profile-dsv41-T-1A", priority="run", ago_s=60)
    small = asks(log, "s", 1, "run-capture-ab-ours-off", priority="low")
    ok, why = G.decide(records(log), small)
    assert ok and "not reserving yet" in why["ahead"][0]["why"]  # 1 free: the big one could not use it
    monkeypatch.setitem(G.RESERVE_AFTER_S, "run", 30.0)  # it has waited 60 s: now it keeps the free GPU
    ok, why = G.decide(records(log), small)
    assert not ok and "reserves the free GPUs" in why["blocking"][0]["why"] and G.decide(records(log), big)[1]["free"] == 1


def test_a_launch_gate_reserves_at_once(log):
    """Tonight: the bench lane stopped its own A/B jobs by hand (SIGSTOP, ab_yield_to_gate.py) so a gate got its GPUs."""
    held(log, 7)
    asks(log, "gate", 2, "lane_a-gate-host-tier")
    ab = asks(log, "ab", 1, "run-capture-ab-vllm-on")
    ok, why = G.decide(records(log), ab)
    assert not ok and why["blocking"][0]["class"] == "launch"


def test_a_dead_owners_want_and_hold_are_ignored(log):
    held(log, 7)
    dead = subprocess.Popen([sys.executable, "-c", "pass"])
    dead.wait()
    asks(log, "ghost", 1, "lane-m-ghost", pid=dead.pid)
    line(log, op="hold", id="h", place="run-x", gpus=1, label="run-x-hold", pid=dead.pid, priority="lane")
    me = asks(log, "me", 1, "run-r2-engine")
    assert G.decide(records(log), me)[0] and G.queue(records(log)) == [q for q in G.queue(records(log)) if q["id"] == "me"]


def test_a_run_holds_its_place_between_its_own_jobs(log):
    """Tonight: lanes held leases across code swaps so a GPU would not go to someone else between their jobs."""
    held(log, 7)
    line(log, op="hold", id="h1", place="inkling-run3", gpus=1, label="run-inkling-run3-hold", priority="lane")
    other = asks(log, "o", 1, "lane-k-later")  # asked while the run swapped its code
    mine = asks(log, "m", 1, "run-inkling-run3-B", priority="lane", place="inkling-run3")
    assert not G.decide(records(log), other)[0]  # the hold stands ahead of it
    ok, why = G.decide(records(log), {**mine, "place": "inkling-run3"})
    assert ok and why["position"] == 1  # the run's want takes the hold's place
    line(log, op="unhold", id="h1")
    line(log, op="acquire", id="m", gpus=1, label="run-inkling-run3-B")
    assert not G.queue(records(log)) or all(q["id"] != "h1" for q in G.queue(records(log)))


def test_a_hold_ends_by_itself(log):
    held(log, 7)
    line(log, ago_s=120, op="hold", id="h", place="p", gpus=1, label="run-p-hold", priority="lane", max_s=60)
    me = asks(log, "me", 1, "run-q-engine")
    assert G.decide(records(log), me)[0]


def test_old_lines_without_a_class_are_classed_by_their_label(log):
    held(log, 7)
    line(log, op="want", id="w", gpus=1, label="lane-m-old")  # written by a process on older code
    me = asks(log, "me", 1, "run-r3-engine")
    ok, why = G.decide(records(log), me)
    assert not ok and why["blocking"][0]["class"] == "lane"


def test_every_grant_logs_who_was_ahead_and_why(log):
    held(log, 7)
    asks(log, "big", 4, "lane-m-big")
    got = {}
    with G.gpu_lease(1, "lane-k-small", poll_s=0.05, wait_s=5) as lid:
        got["id"] = lid
    acq = next(r for r in records(log) if r["op"] == "acquire" and r["id"] == got["id"])
    assert acq["priority"] == "lane" and acq["decision"]["free"] == 1 and acq["decision"]["position"] == 2
    assert acq["decision"]["ahead"][0]["label"] == "lane-m-big" and "not reserving yet" in acq["decision"]["ahead"][0]["why"]
    assert any(r["op"] == "want" and r["id"] == got["id"] and r["priority"] == "lane" for r in records(log))


def test_a_queued_job_runs_after_the_one_ahead_releases_without_any_watcher(log):
    """Tonight: saved_job --after kept T-1A behind the v2 reference job by polling the log. Now the queue does it."""
    held(log, 4)  # 4 free
    order = []
    first_in = threading.Event()

    def job(label, gpus, priority, hold_s):
        with G.gpu_lease(gpus, label, poll_s=0.05, wait_s=10, priority=priority):
            order.append(label)
            first_in.set()
            time.sleep(hold_s)

    ref = threading.Thread(target=job, args=("run-dsv41-reference", 4, "run", 0.4))
    ref.start()
    first_in.wait(5)
    t1a = threading.Thread(target=job, args=("saved-profile-dsv41-T-1A", 4, "low", 0.0))
    ab = threading.Thread(target=job, args=("run-capture-ab-ours-off", 4, "run", 0.0))
    t1a.start()
    time.sleep(0.2)
    ab.start()  # asked later, but a higher class than T-1A
    for t in (ref, t1a, ab):
        t.join(10)
    assert order == ["run-dsv41-reference", "run-capture-ab-ours-off", "saved-profile-dsv41-T-1A"]


def test_lease_low_uses_the_queue_and_yields_only_to_a_higher_class(log):
    held(log, 7)
    asks(log, "lane", 1, "lane-m-waiting")
    assert lease_low.higher_wants("run")[0]["label"] == "lane-m-waiting" and not lease_low.higher_wants("lane")
    assert not lease_low.may_backfill(1)  # the lane could use the free GPU
    line(log, op="acquire", id="lo", gpus=1, label="run-r9-engine")
    assert lease_low.should_yield("run")["label"] == "lane-m-waiting"  # releasing ours would let it run


def test_wants_ahead_take_their_share_and_what_is_left_is_mine(log):
    held(log, 6)  # 2 free
    asks(log, "a", 1, "lane-m-first")
    me = asks(log, "b", 1, "lane-m-second")
    ok, why = G.decide(records(log), me)
    assert ok and "enough were left" in why["ahead"][0]["why"]
    big = asks(log, "c", 2, "lane-m-third")
    assert not G.decide(records(log), big)[0]  # 1 left after the two ahead of it


def test_a_launch_candidates_gate_is_launch_class_by_its_job_kind_or_its_bench_session(log):
    """The lead: quality and speed gates of launch-candidate settings (bench sessions such as
    lane-bench-inkling-ours-release-hosttier-*) go before the lanes, as launch."""
    assert G.class_of({"label": "lane-bench-inkling-ours-release-hosttier-1203-212503"}) == "launch"
    assert G.class_of({"label": "lane-bench-inkling-ours-release-farloop-1203-212142"}) == "launch"
    assert G.class_of({"label": "lane-m-quality", "job_kind": "gate"}) == "launch"  # by its kind, whatever its label
    assert G.class_of({"label": "lane-m-quality"}) == "lane"
    held(log, 7)
    lane = asks(log, "l", 1, "lane-m-early")
    gate = asks(log, "g", 1, "lane-m-quality", job_kind="gate")
    assert G.decide(records(log), gate)[0] and not G.decide(records(log), lane)[0]
    got = {}
    line(log, op="release", id="busy")
    with G.gpu_lease(1, "lane-m-quality-2", poll_s=0.05, wait_s=5, job_kind="gate") as lid:
        got["id"] = lid
    acq = next(r for r in records(log) if r["op"] == "acquire" and r["id"] == got["id"])
    assert acq["priority"] == "launch" and acq["job_kind"] == "gate"


def test_a_lease_handed_to_its_keeper_keeps_its_class_and_place(log):
    line(log, op="acquire", id="L", gpus=1, label="run-r5-engine", priority="lane", place="r5")
    G.hand_over("L", 1, "run-r5-engine", os.getpid())
    last = [r for r in records(log) if r["id"] == "L"][-1]
    assert last["priority"] == "lane" and last["place"] == "r5" and last["handed_over"]
    assert G.class_of(G._active(records(log))["L"]) == "lane"


def test_a_run_class_caller_posts_its_want_at_once_even_while_the_log_is_busy(log, monkeypatch):
    """Tonight: the queued 4-GPU T-1A only posted its want after 90 quiet seconds of the log, which 1-GPU jobs never
    left, so it never reserved. The quiet period now holds the grant, not the want."""
    monkeypatch.setattr(lease_low, "GRACE_S", 3600.0)  # never quiet
    held(log, 7)
    stop = {"now": False}
    th = threading.Thread(target=lambda: pytest.raises(InterruptedError, lambda: lease_low.low_priority_lease(
        4, "saved-profile-dsv41-T-1A", priority="run", should_stop=lambda: stop["now"]).__enter__()))
    th.start()
    time.sleep(0.5)
    assert [w["label"] for w in G.queue(records(log))] == ["saved-profile-dsv41-T-1A"]
    stop["now"] = True
    th.join(10)


def test_a_higher_want_stops_the_fewest_leases_that_lose_the_least_work(log):
    """Tonight a 1-GPU launch want stopped DeepSeek's 4-GPU profile job 5 minutes in, while 1-GPU jobs of the same class
    held GPUs too. Now only the leases that free the GPUs it needs with the least GPU-minutes lost yield."""
    line(log, ago_s=0, op="acquire", id="busy", gpus=1, label="lane-x-busy")
    line(log, ago_s=300, op="acquire", id="big", gpus=4, label="saved-profile-dsv41-T-1A", priority="run")
    line(log, ago_s=420, op="acquire", id="small", gpus=1, label="run-capture-ab-ours", priority="run")
    line(log, ago_s=60, op="acquire", id="young", gpus=1, label="run-capture-ab-vllm", priority="run")
    line(log, op="acquire", id="lane", gpus=1, label="lane-k-x")  # 8 of 8 used
    asks(log, "gate", 1, "lane-bench-accept-vllm-1203")  # launch class, 1 GPU
    w, ids = lease_low.yield_set("run")
    assert w["label"] == "lane-bench-accept-vllm-1203" and ids == {"young"}  # 1 GPU x 60 s: the least work lost
    assert lease_low.should_yield("run", lease_id="big") is None and lease_low.should_yield("run", lease_id="young")
    asks(log, "gate2", 3, "lane-bench-fixed-x")  # behind the first gate: when that one runs, the next is served
    assert lease_low.should_yield("run")  # an older caller without its lease id still sees the blocked want


def test_the_quiet_period_does_not_hold_free_gpus_when_no_higher_class_waits(log, monkeypatch):
    """Tonight T-1A waited 259 s with 4 GPUs free and nobody ahead, because other jobs kept writing the lease log."""
    monkeypatch.setattr(lease_low, "GRACE_S", 3600.0)  # the log is never quiet
    held(log, 4)  # 4 free
    got = {}
    with lease_low.low_priority_lease(4, "saved-profile-dsv41-T-1A", priority="run", wait_s=5) as lid:
        got["id"] = lid
    assert got["id"] and any(r["op"] == "acquire" and r["id"] == got["id"] for r in records(log))
    asks(log, "lane", 1, "lane-m-waiting")  # a higher class waits now: the quiet period holds a run-class grant again
    stop = {"now": False}
    th = threading.Thread(target=lambda: pytest.raises(InterruptedError, lambda: lease_low.low_priority_lease(
        1, "run-r7-engine", should_stop=lambda: stop["now"]).__enter__()))
    th.start()
    time.sleep(0.5)
    assert not any(r["op"] == "acquire" and r.get("label") == "run-r7-engine" for r in records(log))
    stop["now"] = True
    th.join(10)


def test_a_job_whose_gpu_work_has_started_is_not_yielded(tmp_path):
    """Tonight T-1A, 28 minutes into its 4-GPU profile, yielded to three 1-GPU lane wants and left no record."""
    rec = tmp_path / "T-1A.result.apps.jsonl"
    assert not lease_low.gpu_work_started(rec) and not lease_low.gpu_work_started(None)
    rec.write_text('{"event": "starting", "t": 1}\n{"event": "started", "t": 2, "app_id": "ap-1"}\n')
    assert not lease_low.gpu_work_started(rec)  # the image is built, the engine not yet called: it may still yield
    rec.write_text(rec.read_text() + '{"event": "called", "t": 3, "app_id": "ap-1", "call_id": "fc-1"}\n')
    assert lease_low.gpu_work_started(rec)


def test_a_want_its_caller_holds_keeps_its_place_but_reserves_nothing(log):
    """The night of Dec 3-4 replayed (its wants at 23:50:26 and 00:18:23): a lane GPU test (lane-inkling-accept-
    rs-cuda) held itself back while a run- want was open, and decide counted it as taking 1 of the free GPUs first, so
    with 1 GPU free the 1-GPU wants behind it waited on a GPU nobody used (T-1A's wait notes: 'free 1 ... rs-cuda: it
    takes 1 of the free GPU(s) first'). A held want keeps its place but takes and reserves nothing until it asks."""
    held(log, 7)  # 1 free
    asks(log, "q", 4, "run-deepseek-v4-1-flash-h200x4-1203-162207-quality-frozen-1203", "run", ago_s=1500)  # not yet
    asks(log, "t1a", 4, "saved-profile-dsv41-h200x4-1203-T-1A", "run", ago_s=1490)
    rs = asks(log, "rs", 1, "lane-inkling-accept-rs-cuda", "lane", ago_s=600)
    line(log, ago_s=600, op="held", id="rs", held=True)
    nt = asks(log, "nt", 1, "lane-nearties-vllm-chunk1024", "low", ago_s=300)
    ok, why = G.decide(records(log), nt)
    assert ok and why["position"] == 4  # the held test keeps its place ahead of it, and takes nothing
    rs_note = next(a for a in why["ahead"] if a["label"] == "lane-inkling-accept-rs-cuda")
    assert rs_note["held"] and "holds it back" in rs_note["why"]
    line(log, op="held", id="rs", held=False)  # its caller asks again: it is served first
    assert G.decide(records(log), rs)[0] and not G.decide(records(log), nt)[0]


def test_at_0022_the_reserving_run_waits_and_the_lane_test_is_served_when_it_asks(log):
    """00:22: 6 of 8 held; the 4-GPU quality run has waited 2200 s, so it reserves the free GPUs from the wants
    behind it (its class and lower), never from the lane test ahead of it."""
    held(log, 6)
    asks(log, "q", 4, "run-deepseek-v4-1-flash-h200x4-1203-162207-quality-frozen-1203", "run", ago_s=2200)
    asks(log, "t1a", 4, "saved-profile-dsv41-h200x4-1203-T-1A", "run", ago_s=2190)
    rs = asks(log, "rs", 1, "lane-inkling-accept-rs-cuda", "lane", ago_s=260)
    line(log, ago_s=260, op="held", id="rs", held=True)
    ab = asks(log, "ab", 1, "run-reuse-ab-ours-0", "run", ago_s=230)
    ok, why = G.decide(records(log), ab)
    assert not ok and [b["label"] for b in why["blocking"]] == [
        "run-deepseek-v4-1-flash-h200x4-1203-162207-quality-frozen-1203"]  # the reservation, not the held test
    line(log, op="held", id="rs", held=False)
    ok, why = G.decide(records(log), rs)
    assert ok and why["class"] == "lane" and why["ahead"] == []


def test_a_held_want_logs_only_its_changes_and_others_use_the_gpu_meanwhile(log):
    held(log, 7)  # 1 free
    flag, got = {"on": True}, {}

    def held_caller():
        with G.gpu_lease(1, "lane-x-held", wait_s=10, poll_s=0.05, hold=lambda: flag["on"]) as lid:
            got["held_caller"] = lid

    th = threading.Thread(target=held_caller)
    th.start()
    deadline = time.time() + 5
    while not any(r["op"] == "held" for r in records(log)) and time.time() < deadline:
        time.sleep(0.02)
    time.sleep(0.3)  # several polls while held
    with G.gpu_lease(1, "lane-nearties", wait_s=3, poll_s=0.05, priority="low") as lid:
        got["low"] = lid  # behind the held want, served at once
    flag["on"] = False
    th.join(10)
    rid = next(r["id"] for r in records(log) if r.get("label") == "lane-x-held")
    assert [(r["op"], r.get("held")) for r in records(log) if r["id"] == rid] == [
        ("want", None), ("held", True), ("held", False), ("acquire", None), ("release", None)]
    low = next(r for r in records(log) if r["op"] == "acquire" and r["id"] == got["low"])
    assert [a["label"] for a in low["decision"]["ahead"]] == ["lane-x-held"] and low["decision"]["ahead"][0]["held"]


def test_no_job_yields_or_goes_quiet_for_a_want_its_caller_holds(log):
    line(log, ago_s=60, op="acquire", id="young", gpus=1, label="run-capture-ab-vllm", priority="run")
    held(log, 7)  # 8 of 8 used
    asks(log, "rs", 1, "lane-inkling-accept-rs-cuda", "lane")
    line(log, op="held", id="rs", held=True)
    assert lease_low.yield_set("run") == (None, set()) and lease_low.higher_wants("run") == []
    assert lease_low.should_yield("run", lease_id="young") is None and lease_low.should_yield("run") is None
    line(log, op="held", id="rs", held=False)  # it asks: the run-class lease yields to it
    assert lease_low.should_yield("run", lease_id="young")["label"] == "lane-inkling-accept-rs-cuda"
