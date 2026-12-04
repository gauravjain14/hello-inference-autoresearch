"""The operator's GPU concurrency for this workspace: never more than cap() GPUs at once across all arc-* jobs.

This is an operator setting for one Modal account, not a product limit: a run may ask for any GPU count its hardware
allows (arc/spec.py), and jobs larger than the setting queue (arc/lease_low.py). Set it in state/operator.json
({"gpu_cap": N}) or ARC_OPERATOR_GPU_CAP; the file is read on every check, so raising it releases queued jobs.

Order (since 2026-12-03): every caller posts a `want` with its class (launch/gate > lane > run > low) before it leases;
a want is granted only when no live want ahead of it (a higher class, or earlier in its class) takes or reserves the
free GPUs (decide()); a dead owner's want is ignored; a run keeps its queue place between its own jobs (place_hold);
the acquire line records the decision. `python -m arc.gpu_lease` prints the queue.

The lease log is append-only. No file is ever removed: each lease adds an `acquire` line, and later a `release`
line. A lease counts as active while it has no release line and its owner process is still alive, so a crashed
launcher can't hold GPUs forever. A caller that has to wait writes one `want` line (same id, gpus, label) so lower-
priority holders can see it and yield (arc.lease_low); its later `acquire` (or `unwant` on timeout) closes it.
Readers that only know acquire/release ignore `want` lines.

    from arc.gpu_lease import gpu_lease
    with gpu_lease(4, "dsv41-vllm-ref"):
        ...  # start the Modal job here and wait for it to finish
"""
from __future__ import annotations

import contextlib
import fcntl
import json
import math
import os
import re
import threading
import time
import uuid
from pathlib import Path

from arc import canonical

_HERE = Path(__file__).resolve().parents[1]
_CANON_HOME = _HERE.parents[2] if _HERE.parent.name == "snapshots" and _HERE.parents[1].name == "state" else _HERE
# One canonical home for every worktree and snapshot, so all lanes share one ledger and one GPU lease log.
ROOT = Path(os.environ.get("ARC_HOME", str(_CANON_HOME)))
# shared by every checkout: the canonical home's state (arc/canonical.py), whatever ARC_HOME this checkout runs with
LOG = canonical.state("gpu_leases.jsonl", ROOT)
OPERATOR = canonical.state("operator.json", ROOT)
# the canonical home itself (arc/canonical.py: the main worktree), where the shared runs (the fixed benchmark's) and the
# shared knowledge base live, read beside this checkout's own; a test's throwaway home is its own canonical home
CANONICAL = canonical.home(ROOT)
DEFAULT_CAP = 5


def cap() -> int:
    """The operator's GPU concurrency: state/operator.json's gpu_cap, else ARC_OPERATOR_GPU_CAP, else 5."""
    try:
        return int(json.loads(OPERATOR.read_text())["gpu_cap"])
    except (OSError, ValueError, KeyError, TypeError):
        return int(os.environ.get("ARC_OPERATOR_GPU_CAP", DEFAULT_CAP))


def over_cap(gpus: int) -> str | None:
    """Why a run on this many GPUs could never start here, in the words the app's form uses; None when it could."""
    if gpus <= cap():
        return None
    return f"It needs {gpus} GPUs, and the operator runs at most {cap()} at a time. Choose {cap()} or fewer."


CAP = cap()  # the value at import, for callers that only print it; checks call cap()


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def _active(lines: list[dict]) -> dict[str, dict]:
    held: dict[str, dict] = {}
    for rec in lines:
        if rec["op"] == "acquire":
            held[rec["id"]] = rec
        elif rec["op"] == "release":
            held.pop(rec["id"], None)
    return {k: v for k, v in held.items() if _alive(v["pid"])}


def _read(fh) -> list[dict]:
    fh.seek(0)
    return parse(fh.read())


def parse(text: str) -> list[dict]:
    """The log's records. A line that does not parse is a write cut short (a full disk, a killed writer: its writer
    raised, so it holds nothing); it is not a record, and skipping it keeps every reader on the machine working (one such
    line stopped every lease on 2026-12-03 15:52)."""
    out = []
    for line in text.split("\n"):
        if not line.strip():
            continue
        try:
            out.append(json.loads(line))
        except ValueError:
            continue
    return out


def _put(fh, rec: dict) -> None:
    """Append one record (fh opened a+ and locked): on a line of its own even after a write that was cut short."""
    size = os.fstat(fh.fileno()).st_size
    lead = "\n" if size and os.pread(fh.fileno(), 1, size - 1) != b"\n" else ""
    fh.write(lead + json.dumps(rec) + "\n")
    fh.flush()


def wants() -> list[dict]:
    """Callers waiting for GPUs right now: want lines with no acquire/unwant of the same id, owner process alive."""
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with open(LOG, "a+") as fh:
        fcntl.flock(fh, fcntl.LOCK_SH)
        lines = _read(fh)
    open_w: dict[str, dict] = {}
    for rec in lines:
        if rec["op"] == "want":
            open_w[rec["id"]] = rec
        elif rec["op"] in ("acquire", "unwant"):
            open_w.pop(rec["id"], None)
    return [w for w in open_w.values() if _alive(w["pid"])]


def in_use() -> int:
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with open(LOG, "a+") as fh:
        fcntl.flock(fh, fcntl.LOCK_SH)
        return sum(v["gpus"] for v in _active(_read(fh)).values())


def _write(rec: dict) -> None:
    with open(LOG, "a+") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        _put(fh, {**rec, "t": time.strftime("%Y-%m-%dT%H:%M:%S%z")})


GUARD_VERSION = 1  # arc.remote_end.guarded refuses to run with a copy of this file without it (an old worktree)


def mine(label: str) -> str | None:
    """The newest unreleased lease of this process with this label (for a lease helper that yields no id)."""
    with open(LOG, "a+") as fh:
        fcntl.flock(fh, fcntl.LOCK_SH)
        held = _active(_read(fh))
    ids = [k for k, v in held.items() if v["pid"] == os.getpid() and v.get("label") == label]
    return ids[-1] if ids else None


def held(label: str) -> list[dict]:
    """The active leases with this label, whoever owns them (a keeper that took one over included): {id, gpus, pid}."""
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with open(LOG, "a+") as fh:
        fcntl.flock(fh, fcntl.LOCK_SH)
        act = _active(_read(fh))
    return [{"id": k, "gpus": v["gpus"], "pid": v["pid"]} for k, v in act.items() if v.get("label") == label]


def hand_over(lease_id: str, gpus: int, label: str, pid: int) -> None:
    """Another process owns this lease from now on: the same id acquired again, which every reader of the log takes as
    the lease's current owner (arc.remote_end.keep). The lease keeps its class, place and job kind (a promoted run's
    lease stays lane class after its keeper takes it)."""
    with open(LOG, "a+") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        last = next((r for r in reversed(_read(fh)) if r.get("op") == "acquire" and r.get("id") == lease_id), {})
        keep = {k: last[k] for k in ("priority", "place", "job_kind") if k in last}
        _put(fh, {"op": "acquire", "id": lease_id, "gpus": gpus, "label": label, "pid": pid, **keep, "handed_over": True,
                  "t": time.strftime("%Y-%m-%dT%H:%M:%S%z")})


@contextlib.contextmanager
def adopted_lease(lease_id: str):
    """A lease another process handed to this one (hand_over), used like a new one: released when the block ends."""
    try:
        yield lease_id
    finally:
        release(lease_id)


def release(lease_id: str, **note) -> None:
    """Give a lease back. `note` says why, when the releaser knows: a keeper's `why` and `app_stopped_at` (when its
    job's apps stopped, as Modal reported) let the capacity view measure GPUs held after a job ended."""
    _write({"op": "release", "id": lease_id, **{k: v for k, v in note.items() if v not in (None, "")}})


def released(lease_id: str) -> bool:
    with open(LOG) as fh:
        fcntl.flock(fh, fcntl.LOCK_SH)
        return any(r["op"] == "release" and r["id"] == lease_id for r in _read(fh))


# ---- order: every caller posts a want with a priority class; FIFO within a class (the lead, 2026-12-03 evening) -------
# launch/gate > lane > run > low. A want is granted only if no live want ahead of it (a higher class, or earlier in its
# class) could use the free GPUs, or reserves them: a waiter that cannot fit yet keeps the free GPUs from everyone behind
# it once it has waited RESERVE_AFTER_S for its class (so small jobs cannot starve a large one forever). A want or a hold
# whose owner process died is ignored. A run swapping code between its own jobs holds its place (place_hold) without
# holding GPUs. A want whose caller holds it back (gpu_lease's `hold`, logged as `held` lines) keeps its place but takes
# and reserves nothing until it asks again: the night of Dec 3-4 a self-held lane test counted as taking 1 of the free
# GPUs, and the 1-GPU wants behind it waited on a GPU nobody used. Every grant logs who was ahead and why it did not
# block (the acquire line's `decision`).
RANK = {"launch": 0, "gate": 0, "lane": 1, "run": 2, "low": 3}
RESERVE_AFTER_S = {"launch": 0.0, "lane": 600.0, "run": 1800.0, "low": None}
HOLD_MAX_S = 1800.0  # a place hold ends by itself after this long (or when its owner dies)


GATE_LABELS = ("lane_a-", "lane-bench-")  # lane A's gates; the bench lane's sessions (fixed-benchmark loads and the
# quality and speed gates of launch-candidate settings, e.g. lane-bench-inkling-ours-release-hosttier-*)


def class_of(rec: dict) -> str:
    """A record's priority class: a gate by its job kind (`job_kind` "gate": a launch-candidate's quality or speed gate)
    is launch; else its own `priority`; else from its label (lines written before classes existed): lane_a-* and
    lane-bench-* launch, run-* launcher runs, the rest lanes."""
    if rec.get("job_kind") == "gate":
        return "launch"
    c = rec.get("priority")
    if c in RANK:
        return "launch" if c == "gate" else c
    label = str(rec.get("label", ""))
    if label.startswith(GATE_LABELS):
        return "launch"
    if label.startswith("run-"):
        return "run"
    return "lane"


def _epoch(rec: dict) -> float | None:
    try:
        return time.mktime(time.strptime(str(rec.get("t"))[:19], "%Y-%m-%dT%H:%M:%S"))
    except (ValueError, TypeError):
        return None


def queue(lines: list[dict], now: float | None = None) -> list[dict]:
    """The live queue, first served first: open wants and place holds whose owner is alive (a hold also within
    HOLD_MAX_S), each with its class, rank, position (the line of its first want, or of its place's hold), wait, and
    whether its caller holds it back right now (`held`: its last `held` line)."""
    now = time.time() if now is None else now
    open_w: dict[str, dict] = {}
    holds: dict[str, dict] = {}
    held: dict[str, bool] = {}
    for i, rec in enumerate(lines):
        op = rec.get("op")
        if op == "want":
            open_w.setdefault(rec["id"], {**rec, "_seq": i})
        elif op == "held":
            held[rec.get("id")] = bool(rec.get("held"))
        elif op in ("acquire", "unwant"):
            open_w.pop(rec.get("id"), None)
        elif op == "hold":
            holds[rec["id"]] = {**rec, "_seq": i}
        elif op == "unhold":
            holds.pop(rec.get("id"), None)
    live_holds = [h for h in holds.values() if _alive(h["pid"]) and now - (_epoch(h) or now) <= float(h.get("max_s") or HOLD_MAX_S)]
    place_seq: dict[str, int] = {}
    for h in live_holds:
        place_seq[h["place"]] = min(place_seq.get(h["place"], h["_seq"]), h["_seq"])
    out = []
    for w in [x for x in open_w.values() if _alive(x["pid"])] + live_holds:
        cls = class_of(w)
        seq = min(w["_seq"], place_seq.get(w.get("place"), w["_seq"])) if w.get("place") else w["_seq"]
        out.append({"id": w["id"], "op": w["op"], "label": w.get("label"), "gpus": int(w.get("gpus") or 0), "pid": w["pid"],
                    "place": w.get("place"), "class": cls, "rank": RANK[cls], "seq": seq,
                    "waited_s": round(max(0.0, now - (_epoch(w) or now)), 1),
                    "held": w["op"] == "want" and held.get(w["id"], False),
                    **({"max_s": float(w["max_s"])} if w["op"] == "want" and w.get("max_s") else {}),
                    **({"stoppable": True} if w["op"] == "want" and w.get("stoppable") else {})})
    return sorted(out, key=lambda x: (x["rank"], x["seq"]))


def decide(lines: list[dict], me: dict, limit: int | None = None, now: float | None = None) -> tuple[bool, dict]:
    """Whether `me` ({id, gpus, class, place?}, its want already in `lines`) may lease now, and why: the GPUs are free
    and no live want ahead of it could use them or reserves them."""
    limit = cap() if limit is None else limit
    used = sum(v["gpus"] for v in _active(lines).values())
    free = limit - used
    q = queue(lines, now)
    mine = next((w for w in q if w["id"] == me["id"]), None)
    rank = RANK[me["class"]]
    seq = mine["seq"] if mine else len(lines)
    ahead = [w for w in q if w["id"] != me["id"] and not (me.get("place") and w.get("place") == me["place"])
             and (w["rank"], w["seq"]) < (rank, seq)]
    blocking, passed, remaining = [], [], free
    reserver = None  # a reserving want this one backfills behind: the wants after it take only if they could too
    for w in ahead:  # in queue order: each one ahead takes what it can use of the free GPUs first
        why = "higher class" if w["rank"] < rank else "earlier in its class"
        res = RESERVE_AFTER_S.get(w["class"])
        if reserver is not None and w["op"] == "want" and not w["held"] and w["gpus"] <= remaining \
                and not backfill(lines, reserver, w, limit, now)["ok"]:
            passed.append({**_brief(w), "why": f"{why}, but {reserver.get('label')}'s reservation holds it back too "
                                               f"(it cannot backfill): it takes nothing"})
            continue
        if w["held"]:
            passed.append({**_brief(w), "why": f"{why}, but its caller holds it back: it keeps its place and takes or "
                                               f"reserves nothing until it asks"})
        elif w["gpus"] <= remaining:
            remaining -= w["gpus"]
            blocking.append({**_brief(w), "why": f"{why}: it takes {w['gpus']} of the free GPU(s) first"})
        elif res is not None and w["waited_s"] >= res and remaining > 0:
            bf = backfill(lines, w, me, limit, now)
            if bf["ok"]:  # EASY backfill: this want ends before the reserving one can start, so it delays nothing
                passed.append({**_brief(w), "why": f"{why}: it reserves the free GPUs, but {bf['why']}", "backfill": bf})
                reserver = reserver or w
                continue
            blocking.append({**_brief(w), "why": f"{why}: it needs {w['gpus']} and has waited {w['waited_s']:.0f} s, so it "
                                                 f"reserves the free GPUs (after {res:.0f} s for its class)"
                                                 + (f"; no backfill: {bf['why']}" if me.get("max_s") else ""),
                             "backfill": bf})
            remaining = 0
        else:
            passed.append({**_brief(w), "why": f"{why}, but it needs {w['gpus']} and {remaining} are free for it "
                                               f"(not reserving yet)"})
    out = {"class": me["class"], "free": free, "cap": limit, "position": len(ahead) + 1, "ahead": passed}
    if me["gpus"] > free:
        return False, {**out, "why": f"{free} GPU(s) free, {me['gpus']} needed", "blocking": blocking}
    if me["gpus"] > remaining:
        return False, {**out, "why": f"wants ahead take or reserve the free GPUs ({remaining} left of {free})",
                       "blocking": blocking}
    bfs = [p["backfill"] for p in passed if p.get("backfill")]
    return True, {**out, "ahead": passed + [{**b, "why": b["why"] + "; enough were left"} for b in blocking],
                  **({"backfill": bfs[0]} if bfs else {})}


# ---- EASY backfill (the lead, 2026-12-04 07:4x) -------------------------------------------------------------------------
# A want may declare max_s, an upper bound on its run time (bench checks and profiles know theirs). When a large want
# reserves the free GPUs, a smaller want behind it may take them if now + its max_s <= the large want's earliest start:
# the time enough GPUs come free for it, from the holders' declared ends (acquire + max_s) or, without one, their
# measured ends (the p90 run time of this label's earlier leases, at least MEASURED_MIN of them). A holder whose end is
# not known, or already past, makes the earliest start unknown: then nothing backfills. Only a want that can be stopped
# backfills: it declares max_s AND its caller supplies on_overrun (the lead, 07:5x: no default interrupt); the want line
# says so (`stoppable`). A backfilled lease is stopped at its max_s by its on_overrun, so the large want's start is never
# delayed beyond it; any lease with max_s gets an `overrun` line when it runs past it, backfilled or not. On 2026-12-04 07:20-07:37 a
# 4-GPU DeepSeek want reserved 3 free GPUs for about 17 minutes while 15-minute checks waited behind it.
MEASURED_MIN = 3
STEM = re.compile(r"(-\d{4}-\d{6}|-\d{8}-\d{6}\S*|-r\d+|-again\d+|-c\d+|-\d+)$")


def stem(label: str) -> str:
    """A label without its run-specific tail (dates, retry and load numbers): leases of one kind of job share it."""
    label, prev = str(label or ""), None
    while label != prev:
        prev, label = label, STEM.sub("", label)
    return label


def measured_s(lines: list[dict], label: str) -> float | None:
    """The p90 run time of the finished leases whose label has this one's stem (None below MEASURED_MIN of them)."""
    want, first, runs = stem(label), {}, []
    for rec in lines:
        if rec.get("op") == "acquire" and stem(rec.get("label")) == want:
            first.setdefault(rec["id"], _epoch(rec))
        elif rec.get("op") == "release" and rec.get("id") in first and first[rec["id"]] is not None:
            end = _epoch(rec)
            if end is not None:
                runs.append(end - first.pop(rec["id"]))
    if len(runs) < MEASURED_MIN:
        return None
    runs.sort()
    return runs[min(len(runs) - 1, int(math.ceil(0.9 * len(runs))) - 1)]


def ends(lines: list[dict], now: float) -> list[dict]:
    """Every live lease with its expected end: declared (acquire + max_s), measured (acquire + measured_s), or None."""
    firsts: dict = {}
    for rec in lines:
        if rec.get("op") == "acquire":
            firsts.setdefault(rec["id"], rec)
    out = []
    for lid, v in _active(lines).items():
        a = _epoch(firsts.get(lid, v)) or now
        ms = firsts.get(lid, v).get("max_s") or v.get("max_s")
        how, end = (("declared", a + float(ms)) if ms else
                    ((lambda m: ("measured", a + m) if m else ("not known", None))(measured_s(lines, v.get("label")))))
        if end is not None and end < now:
            how, end = f"{how}, already past", None
        out.append({"id": lid, "label": v.get("label"), "gpus": int(v.get("gpus") or 0), "end": end, "how": how})
    return out


def earliest_start(lines: list[dict], w: dict, limit: int, now: float) -> tuple[float | None, str]:
    """When `w` can start at the earliest: GPUs free now plus those the holders with known ends give back, soonest first."""
    hs = ends(lines, now)
    avail = limit - sum(h["gpus"] for h in hs)
    if avail >= w["gpus"]:
        return now, "enough are free now"
    t = None
    for h in sorted((h for h in hs if h["end"] is not None), key=lambda h: h["end"]):
        avail += h["gpus"]
        t = h["end"]
        if avail >= w["gpus"]:
            return t, f"{h['label']} ends by then ({h['how']})"
    unknown = [h["label"] for h in hs if h["end"] is None]
    return None, f"not known: no declared or measured end for {', '.join(map(str, unknown[:3]))}"


def backfill(lines: list[dict], w: dict, me: dict, limit: int, now: float | None = None) -> dict:
    """Whether `me` may take free GPUs that the reserving want `w` holds: me declares max_s and ends by w's earliest
    start."""
    now = time.time() if now is None else now
    if not me.get("max_s"):
        return {"ok": False, "why": "this want declares no max_s"}
    if not me.get("stoppable"):
        return {"ok": False, "why": "this want's caller gives no way to stop it at max_s (on_overrun)"}
    start, how = earliest_start(lines, w, limit, now)
    if start is None:
        return {"ok": False, "why": f"the reserving want's earliest start is {how}"}
    by = now + float(me["max_s"])
    stamp = lambda x: time.strftime("%H:%M:%S", time.localtime(x))  # noqa: E731
    if by > start:
        return {"ok": False, "why": f"it would end by {stamp(by)}, after {w.get('label')}'s earliest start {stamp(start)}"}
    return {"ok": True, "behind": w.get("id"), "behind_label": w.get("label"), "earliest_start": round(start, 1),
            "ends_by": round(by, 1), "max_s": float(me["max_s"]),
            "why": f"this want ends by {stamp(by)} (max_s {float(me['max_s']):.0f} s), before {w.get('label')}'s "
                   f"earliest start {stamp(start)} ({how})"}


def _brief(w: dict) -> dict:
    return {k: w.get(k) for k in ("label", "class", "gpus", "waited_s", "op", "held")}


@contextlib.contextmanager
def gpu_lease(gpus: int, label: str, wait_s: float = 3600, poll_s: float = 20, should_stop=None, hold=None,
              priority: str | None = None, place: str | None = None, on_wait=None, job_kind: str | None = None,
              lease_id: str | None = None, max_s: float | None = None, on_overrun=None):
    """Lease `gpus` under the operator's cap, in order: the want is posted at once with its priority class (default from
    the label: class_of) and is granted only when decide() says so (FIFO within a class, higher classes first, a large
    waiter reserving after a while); the acquire line records the decision. `place`: the caller's queue place (a run's
    id), kept across its jobs by place_hold. Optional: `should_stop()` true ends the wait (InterruptedError, the want
    withdrawn); `hold()` true keeps waiting even when the GPUs are free (a caller's own rule; evaluated outside the log's
    lock); while it holds, a `held` line tells everyone else the want keeps its place but takes and reserves nothing
    (decide); `on_wait(decision)` is told why it waits, at most every 5 minutes. `max_s` (or ARC_LEASE_MAX_S): an
    upper bound on the run time; with `on_overrun` (how to stop the job) the want may backfill behind a reserving one
    (EASY: backfill()), and a backfilled lease is stopped at max_s by on_overrun. Past max_s every lease with one gets an
    `overrun` line."""
    if gpus > cap():  # launcher runs queue before they get here (arc.lease_low); a direct caller is told plainly
        raise ValueError(f"{label}: {gpus} GPUs is more than this operator runs at once ({cap()}; state/operator.json)")
    LOG.parent.mkdir(parents=True, exist_ok=True)
    lease_id = lease_id or uuid.uuid4().hex[:12]  # a caller's own id (a queued load names its want before it posts it)
    cls = class_of({"priority": priority, "label": label, "job_kind": job_kind})
    if max_s is None and os.environ.get("ARC_LEASE_MAX_S"):
        max_s = float(os.environ["ARC_LEASE_MAX_S"])
    me = {"id": lease_id, "gpus": gpus, "class": cls, "place": place, "max_s": max_s, "stoppable": on_overrun is not None}
    extra = {**({"place": place} if place else {}), **({"job_kind": job_kind} if job_kind else {}),
             **({"max_s": float(max_s)} if max_s else {}), **({"stoppable": True} if on_overrun is not None else {})}
    deadline = time.time() + wait_s
    wanted, held_logged, last_note = False, False, 0.0
    while True:
        if should_stop and should_stop():
            if wanted:
                with open(LOG, "a+") as fh:
                    fcntl.flock(fh, fcntl.LOCK_EX)
                    _put(fh, {"op": "unwant", "id": lease_id, "t": time.strftime("%Y-%m-%dT%H:%M:%S%z")})
            raise InterruptedError(f"{label}: stopped while waiting for a GPU lease")
        held = bool(hold and hold())
        with open(LOG, "a+") as fh:
            fcntl.flock(fh, fcntl.LOCK_EX)
            if not wanted:  # every caller is in the queue from its first try: its place is the line of this want
                _put(fh, {"op": "want", "id": lease_id, "gpus": gpus, "label": label, "pid": os.getpid(), "priority": cls,
                          **extra, "t": time.strftime("%Y-%m-%dT%H:%M:%S%z")})
                wanted = True
            if held != held_logged:  # only the changes: the log gets a line when the caller starts or stops holding
                _put(fh, {"op": "held", "id": lease_id, "held": held, "t": time.strftime("%Y-%m-%dT%H:%M:%S%z")})
                held_logged = held
            ok, why = decide(_read(fh), me)
            if ok and not held:
                _put(fh, {"op": "acquire", "id": lease_id, "gpus": gpus, "label": label, "pid": os.getpid(),
                          "priority": cls, **extra, "decision": why,
                          "t": time.strftime("%Y-%m-%dT%H:%M:%S%z")})
                break
        if on_wait and time.time() - last_note > 300:
            on_wait({**why, **({"held_by_caller": True} if held else {})})
            last_note = time.time()
        if time.time() > deadline:
            with open(LOG, "a+") as fh:
                fcntl.flock(fh, fcntl.LOCK_EX)
                _put(fh, {"op": "unwant", "id": lease_id, "t": time.strftime("%Y-%m-%dT%H:%M:%S%z")})
            raise TimeoutError(f"{label}: waited {wait_s}s for {gpus} GPUs ({why.get('why')})")
        wait_for_change(poll_s)
    watch = overrun_watch(lease_id, label, float(max_s), on_overrun if why.get("backfill") else None) if max_s else None
    try:
        yield lease_id
    finally:
        if watch:
            watch.cancel()
        with open(LOG, "a+") as fh:
            fcntl.flock(fh, fcntl.LOCK_EX)
            _put(fh, {"op": "release", "id": lease_id, "t": time.strftime("%Y-%m-%dT%H:%M:%S%z")})


def overrun_watch(lease_id: str, label: str, max_s: float, stop=None) -> threading.Timer:
    """At max_s after the grant, if the lease is still held: an `overrun` line; for a backfilled lease, then `stop()`
    (its caller's on_overrun), so the reserving want it went ahead of is never delayed beyond max_s. Nothing else is
    stopped: a lease that did not backfill only has its overrun recorded."""
    def fire():
        if released(lease_id):
            return
        _write({"op": "overrun", "id": lease_id, "label": label, "max_s": max_s, "stopping": stop is not None,
                "why": "ran past its declared max_s" + ("; backfilled, so its caller stops it" if stop else "")})
        if stop:
            stop()
    t = threading.Timer(max_s, fire)
    t.daemon = True
    t.start()
    return t


CHANGE_STEP_S = 0.5  # how often a waiter looks at the log between its polls


def wait_for_change(poll_s: float, step_s: float = CHANGE_STEP_S) -> bool:
    """Sleep until the lease log changes (a release, an unwant, a new want or hold) or poll_s passes; True on a change.
    A waiter re-decides as soon as GPUs may have come free: idle GPUs while a want waited were 0.66 GPU-hours a day in
    waiters' poll gaps alone (arc/capacity.py attribute, 2026-12-04, "quiet period"). Only the file's size and mtime
    are read, without the lock."""
    def sig():
        try:
            st = os.stat(LOG)
            return st.st_size, st.st_mtime_ns
        except OSError:
            return None
    first, end = sig(), time.time() + poll_s
    while True:
        left = end - time.time()
        if left <= 0:
            return False
        time.sleep(min(step_s, left))
        if sig() != first:
            return True


@contextlib.contextmanager
def place_hold(place: str, gpus: int, label: str, priority: str | None = None, max_s: float = HOLD_MAX_S):
    """Keep a queue place without holding GPUs (a run swapping code between its own jobs): while held, it stands in the
    queue like a want of `gpus` at the line of this hold, and the caller's own leases with the same `place` take its
    position. Ends at the block's end, when the owner dies, or after max_s."""
    hold_id = uuid.uuid4().hex[:12]
    _write({"op": "hold", "id": hold_id, "place": place, "gpus": gpus, "label": label, "pid": os.getpid(),
            "priority": class_of({"priority": priority, "label": label}), "max_s": max_s})
    try:
        yield hold_id
    finally:
        _write({"op": "unhold", "id": hold_id})


def explain() -> list[dict]:
    """The queue as decide() sees it now, first served first (for a person or an agent asking 'who is ahead of me')."""
    with open(LOG, "a+") as fh:
        fcntl.flock(fh, fcntl.LOCK_SH)
        return queue(_read(fh))


def main(argv: list[str] | None = None) -> int:
    """python -m arc.gpu_lease                    # in use, and the queue in order with each entry's class and wait
    python -m arc.gpu_lease hold --place P --gpus N --label L [--priority lane] [--max-s 1800]
                                              # hold a place (until killed or max-s), e.g. while a run swaps its code"""
    import argparse
    import signal

    ap = argparse.ArgumentParser(prog="python -m arc.gpu_lease")
    sub = ap.add_subparsers(dest="cmd")
    h = sub.add_parser("hold")
    h.add_argument("--place", required=True)
    h.add_argument("--gpus", type=int, required=True)
    h.add_argument("--label", required=True)
    h.add_argument("--priority", choices=sorted(RANK), default=None)
    h.add_argument("--max-s", type=float, default=HOLD_MAX_S)
    a = ap.parse_args(argv)
    if a.cmd == "hold":
        signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
        with place_hold(a.place, a.gpus, a.label, a.priority, a.max_s):
            try:
                time.sleep(a.max_s)
            except KeyboardInterrupt:
                pass
        return 0
    print(f"{in_use()}/{cap()} GPUs leased")
    for w in explain():
        print(f"  {w['class']:6} {w['op']:4} {w['gpus']} GPU(s) {w['label']} waited {w['waited_s']:.0f} s"
              + ("  (held back by its caller: reserves nothing)" if w["held"] else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
