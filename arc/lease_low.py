"""A low-priority GPU lease for launcher runs: the live lanes keep priority over the operator's GPU concurrency.

arc.gpu_lease is first come, first served, and every live lane polls it every 20 s. A launcher run polls too, but it
only takes free GPUs after the lease log has been quiet for GRACE_S, so a lane waiting for a GPU that just freed
gets it first. While a higher-priority caller has a `want` open, it only backfills GPUs that caller could not use
anyway (it is blocked by other lanes' leases), and should_yield() tells it to stop at its next safe point as soon as
releasing the launcher's GPUs would let that caller run
(PLAN.md, GPU scheduling policy: short 1-GPU loops, then lane A's batched gates, then launcher runs). The cap itself
is still enforced by arc.gpu_lease (under its file lock), never here.

    from arc.lease_low import low_priority_lease
    with low_priority_lease(1, "run-<id>-reference", on_wait=print):
        ...  # start the Modal job here and wait for it

A lease cannot be taken back once granted, so a launcher job holds GPUs for one bounded phase at a time.
"""
from __future__ import annotations

import contextlib
from pathlib import Path
import json
import os
import signal
import time
from datetime import datetime

from arc import gpu_lease

GRACE_S = 90.0  # > 4 lane poll periods (gpu_lease's default poll_s is 20 s)
# a job's lease outlives its Modal function's timeout by its app's creation and the check that it ended: its max_s for
# backfill (arc.gpu_lease.backfill) is the function's timeout plus this
LEASE_SLACK_S = 600.0
POLL_S = 30.0


def _last_event_age() -> float:
    """Seconds since the last acquire/release line in the lease log (inf if the log is empty)."""
    try:
        lines = gpu_lease.LOG.read_text().splitlines()
    except OSError:
        return float("inf")
    for ln in reversed(lines):
        if not ln.strip():
            continue
        try:
            t = datetime.strptime(json.loads(ln)["t"], "%Y-%m-%dT%H:%M:%S%z").timestamp()
            return max(0.0, time.time() - t)
        except (ValueError, KeyError):
            continue
    return float("inf")


LOW = "run-"  # launcher runs: the lowest priority under PLAN.md's GPU scheduling policy


def higher_wants(than: str = "run") -> list[dict]:
    """Waiting callers that outrank class `than` (arc.gpu_lease: launch/gate > lane > run > low): live wants and place
    holds, first served first. A want its caller holds back is not waiting for GPUs: nothing yields or quiets for it."""
    with open(gpu_lease.LOG, "a+") as fh:
        q = gpu_lease.queue(gpu_lease._read(fh))
    return [w for w in q if w["rank"] < gpu_lease.RANK[than] and not w["held"]]


def _launcher_held(than: str = "run") -> int:
    """GPUs held by leases of class `than` or lower (the ones that would yield)."""
    with open(gpu_lease.LOG, "a+") as fh:
        act = gpu_lease._active(gpu_lease._read(fh))
    return sum(v["gpus"] for v in act.values() if gpu_lease.RANK[gpu_lease.class_of(v)] >= gpu_lease.RANK[than])


def blocked_by_us(than: str = "run") -> list[dict]:
    """Higher-class waiters that leases of class `than` or lower are keeping out: they don't fit now, but would if
    every such lease released its GPUs. (A waiter blocked by higher holders is not ours to unblock.)"""
    free = gpu_lease.cap() - gpu_lease.in_use()
    held = _launcher_held(than)
    return [w for w in higher_wants(than) if free < w["gpus"] <= free + held]


STRICT = ("lane_a-",)  # lane A's gates: class launch, which reserves the free GPUs at once (gpu_lease.RESERVE_AFTER_S)


def may_backfill(gpus: int) -> bool:
    """Kept for callers outside the lease: whether free GPUs may be taken by a run-class caller now (gpu_lease.decide
    is the rule itself: no live want ahead could use or reserves them)."""
    with open(gpu_lease.LOG, "a+") as fh:
        lines = gpu_lease._read(fh)
    ok, _ = gpu_lease.decide(lines, {"id": "probe", "gpus": gpus, "class": "run"})
    return ok


def lane_a_waiting() -> bool:
    """An open lane_a-* want (class launch)."""
    return any(w["class"] == "launch" for w in higher_wants("lane"))


@contextlib.contextmanager
def lane_priority_lease(gpus: int, label: str, wait_s: float = 12 * 3600, should_stop=None, place: str | None = None):
    """A launcher run the operator raised to lane priority (the run's control stream, `priority_set`): a lane-class want
    in the queue (gpu_lease), served in order with the lanes. Its jobs do not yield to lanes once started
    (orchestrator: `lane_priority`)."""
    with gpu_lease.gpu_lease(gpus, label, wait_s=wait_s, poll_s=POLL_S / 2, should_stop=should_stop, priority="lane",
                             place=place) as lease_id:
        yield lease_id


def yield_set(than: str = "run") -> tuple[dict | None, set[str]]:
    """The first higher-class waiter that leases of class `than` or lower keep out, and the fewest of those leases whose
    release lets it run, chosen to lose the least work: the lowest class first, then the fewest GPU-minutes held (GPUs x
    time since acquired). Tonight a 1-GPU launch want stopped a 4-GPU profile job 5 minutes in, while 1-GPU jobs of the
    same class held GPUs too: every lease of the class yielded."""
    with open(gpu_lease.LOG, "a+") as fh:
        lines = gpu_lease._read(fh)
    act = gpu_lease._active(lines)
    free = gpu_lease.cap() - sum(v["gpus"] for v in act.values())
    rank = gpu_lease.RANK[than]
    now = time.time()
    cands = [(k, v) for k, v in act.items() if gpu_lease.RANK[gpu_lease.class_of(v)] >= rank]
    for w in gpu_lease.queue(lines):
        if w["held"] or w["rank"] >= rank or w["gpus"] <= free or free + sum(v["gpus"] for _, v in cands) < w["gpus"]:
            continue  # (a want its caller holds back would not take the GPUs: no job loses work for it)
        order = sorted(cands, key=lambda kv: (-gpu_lease.RANK[gpu_lease.class_of(kv[1])],
                                              kv[1]["gpus"] * max(0.0, now - (gpu_lease._epoch(kv[1]) or now))))
        chosen, got = set(), free
        for k, v in order:
            if got >= w["gpus"]:
                break
            chosen.add(k)
            got += v["gpus"]
        return w, chosen
    return None, set()


def should_yield(than: str = "run", lease_id: str | None = None) -> dict | None:
    """A job of class `than` or lower holding GPUs yields (stops at its next safe point and releases them) when its lease
    is in the yield set of a waiting higher-class caller (yield_set: the fewest leases, least work lost). Without
    `lease_id` (older callers): whenever releasing would let such a caller run."""
    if lease_id is None:
        b = blocked_by_us(than)
        return b[0] if b else None
    w, ids = yield_set(than)
    return w if w is not None and lease_id in ids else None


def wait_state(gpus: int, than: str = "run") -> dict:
    used = gpu_lease.in_use()
    hw = higher_wants(than)
    limit = gpu_lease.cap()
    return {"in_use": used, "cap": limit, "free": limit - used, "want": gpus, "exceeds_operator": gpus > limit,
            "quiet_s": round(min(_last_event_age(), 1e9)),
            "higher_waiting": [{"label": w["label"], "gpus": w["gpus"], "class": w["class"]} for w in hw]}


@contextlib.contextmanager
def low_priority_lease(gpus: int, label: str, wait_s: float = 12 * 3600, on_wait=None, should_stop=None,
                       promoted=None, priority: str | None = None, place: str | None = None,
                       max_s: float | None = None, on_overrun=None):
    """A launcher run's lease: class run (run-* labels) or low (others), or lane when `promoted()` is true when it starts
    waiting. Its want is in the queue at once (gpu_lease: higher classes and earlier wants first, a large waiter
    reserving); a run- or low-class caller also waits for the log to be quiet GRACE_S first, so a lane process still on
    older code (which posts its want only once it is blocked) gets a GPU that just freed. A request for more GPUs than the
    operator runs at once waits for the operator, with no deadline. `max_s` and `on_overrun` (how to stop the job): it
    may backfill behind a reserving want (arc.gpu_lease.backfill) and is stopped at max_s if it did."""
    deadline = time.time() + wait_s
    last_note = 0.0
    cls = "lane" if promoted and promoted() else (priority or gpu_lease.class_of({"label": label, "priority": None}))
    if cls == "lane" and not label.startswith("run-") and priority is None and not (promoted and promoted()):
        cls = "low"  # an unclassed label outside the lanes' own: a launcher-side tool
    while True:
        if should_stop and should_stop():
            raise InterruptedError(f"{label}: stopped while waiting for a GPU lease")
        st = wait_state(gpus, than="run" if cls != "lane" else "lane")
        if st["exceeds_operator"]:  # queued until the operator runs this many GPUs at once: no deadline
            deadline = max(deadline, time.time() + wait_s)
        else:  # in the queue now; the quiet period is a hold on the grant, never on posting the want (a want posted
            break  # late never reserved: tonight's 4-GPU T-1A waited while 1-GPU jobs kept the log busy)
        if time.time() > deadline:
            raise TimeoutError(f"{label}: waited {wait_s / 3600:.1f} h for {gpus} GPU(s); {st}")
        if on_wait and time.time() - last_note > 300:
            on_wait({**st, "priority": cls})
            last_note = time.time()
        time.sleep(POLL_S)
    # the quiet period holds the grant only while a higher-class caller waits (one on older code posts its want only once
    # it is blocked; this gives it the GPU that just freed); with none waiting, free GPUs go to the queue at once (tonight
    # T-1A, first of the run class with 4 GPUs free, was held 259 s while other jobs kept writing the lease log)
    quiet = (lambda: _last_event_age() < GRACE_S and bool(higher_wants(than=cls))) if cls != "lane" else None
    with gpu_lease.gpu_lease(gpus, label, wait_s=max(60.0, deadline - time.time()), poll_s=POLL_S / 2,
                             should_stop=should_stop, priority=cls, place=place, hold=quiet, max_s=max_s,
                             on_overrun=on_overrun,
                             on_wait=(lambda d: on_wait({**wait_state(gpus, than=cls), **d, "priority": cls}))
                             if on_wait else None) as lease_id:  # the queue's decision, with the count and the use
        yield lease_id


def gpu_work_started(record) -> bool:
    """Whether the job's GPU work has begun: its launcher record (arc/remote_end.py) has a `called` event."""
    try:
        return any('"called"' in ln for ln in Path(record).read_text().splitlines()) if record is not None else False
    except OSError:
        return False


def run_yielding(argv: list[str], gpus: int, label: str, cwd: str | None = None, log=None, poll_s: float = 15.0,
                 on_wait=None, *, app: str, record=None, promoted=None, priority: str | None = None,
                 place: str | None = None, max_s: float | None = None) -> int:
    """Run a GPU command under a low-priority lease; if a higher-priority caller starts waiting for GPUs that are not
    free, stop it (SIGTERM to its process group), release the lease, and run it again when the window frees. However
    the command ends, the lease is kept until the job has ended on Modal: `app` is the name of the app it
    starts and `record` the launcher's record of it (arc/remote_end.py). Without a record no app is stopped from here.
    `promoted()` true: the job waits at lane priority (a want the lanes see) and, once started, does not yield.
    `max_s`: an upper bound on the job's lease (its timeout plus LEASE_SLACK_S): the job may backfill behind a reserving
    want, and if it did, at max_s it is stopped (its process, then its app is checked ended) and run again later, as
    after a yield. For launcher-side tools outside the orchestrator (which has the same logic around its jobs)."""
    import subprocess

    from arc import remote_end

    job: dict = {"held": False, "proc": None, "stop": False, "overrun": False}

    def overrun():  # a backfilled lease past its max_s (gpu_lease's overrun watch): stop the job, run it again later
        job["overrun"] = True

    def first():  # the first stop signal (remote_end.on_first_stop); while a job is held it raises nothing
        if not job["held"]:
            raise KeyboardInterrupt("asked to stop")
        job["stop"] = True
        if job["proc"] is not None:
            with contextlib.suppress(ProcessLookupError, PermissionError):
                os.killpg(job["proc"].pid, signal.SIGTERM)

    remote_end.on_first_stop(first)
    while True:
        yielded = None
        job["overrun"] = False
        with low_priority_lease(gpus, label, on_wait=on_wait, promoted=promoted, priority=priority, place=place,
                                max_s=max_s, on_overrun=overrun if max_s else None) as lease_id:
            job["held"] = True
            if record is not None:
                n = 1
                while record.exists():  # an earlier attempt's record is renamed, never overwritten
                    to = record.with_name(f"{record.name}.attempt-{n}")
                    if not to.exists():
                        record.rename(to)
                    n += 1
                remote_end.keep(lease_id, gpus, label, app, record, None)
            if record is not None:
                remote_end.note_event(record, "spawning")
            try:
                p = job["proc"] = subprocess.Popen(argv, cwd=cwd, stdout=log, stderr=subprocess.STDOUT if log else None,
                                                   start_new_session=True)
            except Exception:
                if record is not None:  # no process was made, so it can have started nothing
                    remote_end.note_event(record, "spawn_failed")
                raise
            rc = None
            try:
                if record is not None:
                    remote_end.note_event(record, "spawned", pid=p.pid, born=remote_end.born(p.pid))
                until = time.time() + poll_s
                while p.poll() is None:
                    time.sleep(min(0.5, poll_s))
                    if job["stop"]:  # a stop signal: the job was told; once it has ended it is checked like any other
                        remote_end.stop_process(p)
                        break
                    if job["overrun"]:  # backfilled and past its max_s: the reserving want goes first
                        remote_end.stop_process(p)
                        yielded = {"label": f"the want it backfilled behind (its max_s of {max_s:.0f} s ran out)",
                                   "gpus": gpus}
                        break
                    if time.time() < until:
                        continue
                    until = time.time() + poll_s
                    lane = (promoted and promoted()) or priority in ("lane", "launch", "gate")
                    than = priority or "run"  # a lane-class job does not yield; a low one yields to run-class wants too
                    # a job whose GPU work has started (its record has a "called" event) runs to its end: stopping it
                    # loses everything it measured (tonight DeepSeek's T-1A, 28 minutes into its profile on 4 GPUs,
                    # yielded to three 1-GPU lane wants and left no record); the waiter reserves the GPUs instead
                    yielded = None if lane or gpu_work_started(record) else should_yield(than, lease_id=lease_id)
                    if yielded:
                        remote_end.stop_process(p)
                        break
                rc = p.wait()
            finally:
                if rc is None:  # this process was stopped, or its watch failed
                    remote_end.stop_process(p)
                try:
                    remote_end.confirm(app, record)  # every way out, a normal end too
                finally:
                    job["held"], job["proc"] = False, None
            if job["stop"]:
                raise KeyboardInterrupt("asked to stop")
        if not yielded:
            return rc
        if on_wait:
            on_wait({"yielded_to": yielded.get("label"), "gpus": yielded.get("gpus")})
