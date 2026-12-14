"""Capacity (lane U's IA, docs/app_ia.md section 10): what every GPU is doing, the queue in order with the lease
system's own reason for each want, and 24 hours of history, all read from the lease log (state/gpu_leases.jsonl,
arc/gpu_lease.py). Served at GET /app/capacity.

  now        cap, GPUs in use and free; each lease held: GPUs, label, since, class, its run or setting, holder alive
  queue      open wants and place holds in the order the lease system serves them (gpu_lease.queue), each with its
             class, wait, and gpu_lease.decide()'s verdict and reason (blocked by whom, reserving, held back)
  reserving  the wants that keep the free GPUs from those behind them (waited past their class's reserve time)
  classes    per class: GPUs held, wants and GPUs wanted
  history    the last `hours` (default 24): GPU-hours by class and by model, and idle GPU-hours while a want waited
             (free GPUs, under the cap, during any time a live want was open). A lease whose holder is gone with no
             release line has no known end: it is counted to its holder's last line in the log and listed apart.
"""
from __future__ import annotations

import re
from pathlib import Path
import time
from datetime import datetime

from arc import gpu_lease

MODEL_KEYS = (("inkling", "thinkingmachines/Inkling-2-Mini"),
              ("deepseek-v41-flash-1214", "deepseek-ai/DeepSeek-V4.1-Flash-1214"),
              ("dsv41-1214", "deepseek-ai/DeepSeek-V4.1-Flash-1214"),
              ("dsv41", "deepseek-ai/DeepSeek-V4.1-Flash"),
              ("deepseek-v4-1-flash", "deepseek-ai/DeepSeek-V4.1-Flash"), ("qwen3", "Qwen/Qwen3-30B-A3B-Instruct-2507"),
              ("gpt-oss", "openai/gpt-oss-20b"))
FIXED = re.compile(r"^lane-bench-fixed-(?P<model>.+?)-(?P<engine>resin|vllm)-(?:(?P<setting>.+?)-)?c(?P<conc>\d+)")
RUN = re.compile(r"^run-(?P<run>.+?)-j-")


def _t(rec: dict) -> float | None:
    t = rec.get("t")
    if not isinstance(t, str):
        return None
    for fmt in ("%Y-%m-%dT%H:%M:%S%z", "%Y-%m-%dT%H:%M:%S"):
        try:
            return datetime.strptime(t[:24] if fmt.endswith("%z") else t[:19], fmt).timestamp()
        except ValueError:
            continue
    return None


def owner_of(label: str | None) -> dict:
    """What a lease's label says it is for: a fixed-benchmark load (model, engine, setting, users), a launcher run's
    job (run), or a lane's own label; and the model when the label names one."""
    label = str(label or "")
    out: dict = {"label": label}
    m = FIXED.match(label)
    if m:
        out.update(kind="fixed-benchmark load", engine=m.group("engine"), setting=m.group("setting"),
                   conc=int(m.group("conc")))
    elif RUN.match(label):
        out.update(kind="run job", run=RUN.match(label).group("run"))
    else:
        out.update(kind="lane")
    low = label.lower()
    out["model"] = next((mdl for k, mdl in MODEL_KEYS if k in low), None)
    return out


def _held(lines: list[dict], now: float) -> list[dict]:
    first: dict[str, dict] = {}
    for rec in lines:
        if rec.get("op") == "acquire":
            first.setdefault(rec["id"], rec)
    act = gpu_lease._active(lines)
    out = []
    for lid, rec in act.items():
        since = _t(first.get(lid, rec))
        out.append({"id": lid, "gpus": int(rec.get("gpus") or 0), "since": first.get(lid, rec).get("t"),
                    "held_h": round((now - since) / 3600, 2) if since else None, "class": gpu_lease.class_of(rec),
                    "pid": rec.get("pid"), "handed_over": bool(rec.get("handed_over")), **owner_of(rec.get("label"))})
    return sorted(out, key=lambda x: str(x["since"]))


def snapshot(lines: list[dict] | None = None, now: float | None = None, limit: int | None = None,
             hours: float = 24.0) -> dict:
    if lines is None:
        with open(gpu_lease.LOG) as fh:
            lines = gpu_lease.parse(fh.read())
    now = time.time() if now is None else now
    given = limit  # the attribution takes the cap's history unless a cap is given
    limit = gpu_lease.cap() if limit is None else limit
    held = _held(lines, now)
    used = sum(h["gpus"] for h in held)
    q = gpu_lease.queue(lines, now)
    queue = []
    for pos, w in enumerate(q, 1):
        row = {"position": pos, "id": w["id"], "op": w["op"], "gpus": w["gpus"], "class": w["class"],
               "waited_min": round(w["waited_s"] / 60, 1), "held_back": w["held"], **owner_of(w.get("label"))}
        if w["op"] == "want":
            ok, why = gpu_lease.decide(lines, {"id": w["id"], "gpus": w["gpus"], "class": w["class"],
                                               "place": w.get("place")}, limit, now)
            row.update(grantable_now=ok, why=why.get("why") or "free GPUs and nothing ahead needs them",
                       blocking=why.get("blocking") or [], free_for_it=why.get("free"), reserving=False)
        else:
            row.update(grantable_now=None, why="a place hold: a run keeps its place between its own jobs",
                       blocking=[], reserving=False)
        queue.append(row)
    # a want reserves when decide() names it, for a want behind it, as keeping the free GPUs (it cannot fit yet and
    # has waited past its class's reserve time); with no GPU free nothing is being reserved
    reserving_labels = {(b.get("label"), b.get("gpus")) for w in queue for b in w.get("blocking") or []
                        if "reserves the free GPUs" in str(b.get("why"))}
    for w in queue:
        w["reserving"] = (w["label"], w["gpus"]) in reserving_labels
    classes: dict[str, dict] = {}
    for c in gpu_lease.RANK:
        if c == "gate":
            continue
        classes[c] = {"gpus_held": sum(h["gpus"] for h in held if h["class"] == c),
                      "wants": sum(1 for w in queue if w["class"] == c and w["op"] == "want"),
                      "gpus_wanted": sum(w["gpus"] for w in queue if w["class"] == c and w["op"] == "want")}
    return {"now": {"cap": limit, "in_use": used, "free": limit - used, "held": held},
            "queue": queue, "reserving": [w for w in queue if w.get("reserving")], "classes": classes,
            "history": {**history(lines, now, hours, limit), "attribution": attribution_range(lines, now, hours, given)},
            "source": str(gpu_lease.LOG), "t": now}


def history(lines: list[dict], now: float, hours: float = 24.0, limit: int | None = None) -> dict:
    """GPU-hours by class and by model over the last `hours`, and idle GPU-hours while a want waited."""
    t0 = now - hours * 3600
    limit = gpu_lease.cap() if limit is None else limit
    acq: dict[str, dict] = {}
    rel: dict[str, float] = {}
    want_open: dict[str, float] = {}
    want_close: dict[str, float] = {}
    last_by_pid = pid_last_seen(lines)
    for rec in lines:
        t, op, lid = _t(rec), rec.get("op"), rec.get("id")
        if t is None:
            continue
        if op == "acquire":
            acq.setdefault(lid, {**rec, "_t": t})
            want_close.setdefault(lid, t)
        elif op == "release":
            rel.setdefault(lid, t)
        elif op == "want":
            want_open.setdefault(lid, t)
        elif op == "unwant":
            want_close.setdefault(lid, t)
    alive = gpu_lease._active(lines)
    intervals, unknown = [], []
    for lid, a in acq.items():
        end = rel.get(lid)
        if end is None:
            if lid in alive:
                end = now
            else:  # the holder is gone and wrote no release: its last line is the last we know of it
                end = last_by_pid.get(a.get("pid"), a["_t"])
                unknown.append({"id": lid, "label": a.get("label"), "gpus": a.get("gpus"), "counted_to": end})
        s, e = max(a["_t"], t0), min(end, now)
        if e > s:
            intervals.append((s, e, int(a.get("gpus") or 0), gpu_lease.class_of(a), owner_of(a.get("label"))["model"]))
    by_class: dict[str, float] = {}
    by_model: dict[str, float] = {}
    for s, e, g, c, m in intervals:
        by_class[c] = by_class.get(c, 0.0) + g * (e - s) / 3600
        by_model[m or "other"] = by_model.get(m or "other", 0.0) + g * (e - s) / 3600
    # idle while waiting: sweep the events; free = cap - in use, counted while any want is open
    ev = []
    for s, e, g, *_ in intervals:
        ev += [(s, "use", g), (e, "use", -g)]
    for lid, s in want_open.items():
        e = want_close.get(lid, now if lid in {w["id"] for w in gpu_lease.queue(lines, now)} else s)
        s, e = max(s, t0), min(e, now)
        if e > s:
            ev += [(s, "want", 1), (e, "want", -1)]
    ev.sort()
    use = waiting = 0
    last = t0
    idle = 0.0
    for t, kind, d in ev:
        if waiting > 0 and t > last:
            idle += max(0, limit - use) * (t - last) / 3600
        last = max(last, t)
        if kind == "use":
            use += d
        else:
            waiting += d
    if waiting > 0 and now > last:
        idle += max(0, limit - use) * (now - last) / 3600
    r = lambda d: {k: round(v, 3) for k, v in sorted(d.items(), key=lambda kv: -kv[1])}  # noqa: E731
    return {"hours": hours, "gpu_hours_by_class": r(by_class), "gpu_hours_by_model": r(by_model),
            "gpu_hours_total": round(sum(by_class.values()), 3), "gpu_hours_available": round(limit * hours, 1),
            "idle_gpu_hours_while_wants_waited": round(idle, 3), "no_release_holder_gone": unknown[-20:],
            "no_release_count": len(unknown)}


# ---- why GPUs sat free while wants waited (the lead, 2026-12-04) ---------------------------------------------------
POLL_S = 20.0  # gpu_lease's default poll: a want grantable for at most this long has simply not polled yet
CAUSES = {
    "quiet period": "grantable, and its caller had not polled yet (gpu_lease waits poll_s between tries)",
    "caller hold": "its caller held it back (a `held` line: gpu_lease's hold(), the caller's own rule)",
    "grantable, not taken": "grantable for longer than a poll with no `held` line: a caller that polls slowly, a hold "
                            "from before held lines were logged (Dec 3-4), or GPUs in use that this log does not record "
                            "(leases in per-checkout logs before the shared one): an upper bound",
    "a large want's reservation": "a want that cannot fit yet has waited past its class's reserve time and keeps the "
                                  "free GPUs from smaller wants behind it",
    "crash-looping container": "the GPU was freed by a lease shorter than 3 minutes whose label had 3 or more such "
                               "leases in the hour: a job that dies at startup and is tried again",
    "no waiting want fits": "every waiting want needs more GPUs than are free: capacity, not the queue",
    "the queue's own rule": "decide() refused a want that fits for a reason above none of the others (class or order)",
}
FIXES = {
    "caller hold": "caller-hold removal (Dec 3-4: a held want keeps its place but takes and reserves nothing); a caller's "
                   "own hold() on free GPUs is its rule, not the queue's",
    "crash-looping container": "startup watchdog (lane-job-watchdog: a job that fails at startup is stopped, not retried "
                               "in a loop)",
    "a large want's reservation": "EASY backfill (gpu_lease.backfill, 2026-12-04): a want that declares max_s and ends "
                                  "before the large want's earliest start takes the reserved GPUs; the reservation "
                                  "itself stays (RESERVE_AFTER_S: no large want starves)",
    "no waiting want fits": "not a lease fault: no fix in the queue",
    "quiet period": "wake on change (this branch): a waiter re-decides as soon as the lease log changes, not after "
                    "poll_s",
    "grantable, not taken": "partly: held lines (tonight) name a caller's hold from now on; wake on change shortens a "
                            "slow poller's gap; unrecorded use before the shared log is history",
    "the queue's own rule": "not covered by tonight's fixes",
}


def pid_last_seen(lines: list[dict]) -> dict:
    """Each pid's last sign of life in the log: its own lines, and the release of a lease it acquired (a release line
    names the lease, not the pid, and is written by the holder or its keeper when the job ends)."""
    last: dict = {}
    owner: dict = {}
    for rec in lines:
        t = _t(rec)
        if t is None:
            continue
        if rec.get("pid") is not None:
            last[rec["pid"]] = max(last.get(rec["pid"], 0.0), t)
            if rec.get("op") == "acquire":
                owner.setdefault(rec["id"], set()).add(rec["pid"])
        elif rec.get("op") == "release":
            for pid in owner.get(rec.get("id"), ()):
                last[pid] = max(last.get(pid, 0.0), t)
    return last


def _alive_at(lines: list[dict], now: float):
    """A pid counts as alive at time t when it is alive now or showed life at or after t (pid_last_seen: the log has no
    death times)."""
    last = pid_last_seen(lines)
    live = {p for p in last if gpu_lease._alive(p)}
    return lambda pid, t: pid in live or last.get(pid, -1.0) >= t


def cap_history(lines: list[dict], alive, operator: Path | None = None) -> list[tuple[float, int]]:
    """[(t, cap)]: the cap the lease system used. Measured where the log says it: every acquire's decision records its
    cap (since 2026-12-04). Before that, the operator settings file's value from its last change (its mtime) on, and
    for the time before that change the most GPUs the replay held at once at least 10 times (a cap is reached often;
    the replay's count is off by one now and then, so a peak seen once or twice is not taken)."""
    stated = [(_t(r), r["decision"]["cap"]) for r in lines
              if r.get("op") == "acquire" and isinstance((r.get("decision") or {}).get("cap"), int) and _t(r)]
    operator = gpu_lease.OPERATOR if operator is None else operator
    try:
        changed, now_cap = operator.stat().st_mtime, gpu_lease.cap()
    except OSError:
        changed, now_cap = None, gpu_lease.cap()
    first_stated = min((t for t, _c in stated), default=None)
    out: list[tuple[float, int]] = []
    if changed is not None:
        counts: dict[int, int] = {}
        prefix: list[dict] = []
        real = gpu_lease._alive
        try:
            for rec in sorted(lines, key=lambda r: _t(r) or 0.0):
                t = _t(rec)
                prefix.append(rec)
                if t is None or t >= changed:
                    continue
                gpu_lease._alive = lambda pid, _t0=t: alive(pid, _t0)  # noqa: E731
                n = sum(int(v.get("gpus") or 0) for v in gpu_lease._active(prefix).values())
                counts[n] = counts.get(n, 0) + 1
        finally:
            gpu_lease._alive = real
        before = max((n for n, k in counts.items() if k >= 10), default=None)
        if before:
            out.append((0.0, before))
        out.append((changed, now_cap))
    else:
        out.append((0.0, now_cap))
    if first_stated is not None:
        out = [(t, c) for t, c in out if t < first_stated]
        for t, c in sorted(stated):
            if not out or out[-1][1] != c:
                out.append((t, c))
    return out


def _alive_latest(lines: list[dict], now: float, cap_at) -> callable:
    """Liveness with every lease that was never released held as long as the lease system's own grants allow: an
    acquire proves the GPUs it took were free, so when holding every such lease would leave too few, the oldest of them
    had ended by then. Other pids as _alive_at. With _alive_at (such a lease ends at its holder's last line) this
    brackets what the log cannot say: when a holder that never released died."""
    base = _alive_at(lines, now)
    released = {r.get("id") for r in lines if r.get("op") == "release"}
    first: dict = {}
    for r in lines:
        if r.get("op") == "acquire" and r.get("id") not in released:
            first.setdefault(r["id"], r)
    orphan = {lid: r for lid, r in first.items() if not gpu_lease._alive(r.get("pid"))}
    death: dict = {}  # pid -> time it had ended by
    held: dict[str, dict] = {}
    for r in sorted(lines, key=lambda x: _t(x) or 0.0):
        t = _t(r)
        if t is None:
            continue
        if r.get("op") == "release":
            held.pop(r.get("id"), None)
            continue
        if r.get("op") != "acquire":
            continue
        live = {k: v for k, v in held.items() if k != r["id"] and (
            (v["pid"] not in death or death[v["pid"]] > t) if k in orphan else base(v["pid"], t))}
        over = sum(int(v.get("gpus") or 0) for v in live.values()) + int(r.get("gpus") or 0) - cap_at(t)
        for k in sorted((k for k in live if k in orphan), key=lambda k: _t(live[k]) or 0.0):
            if over <= 0:
                break
            death[live[k]["pid"]] = t
            over -= int(live[k].get("gpus") or 0)
        held[r["id"]] = r
    orphan_pids = {r.get("pid") for r in orphan.values()}

    def alive(pid, t):
        if pid in orphan_pids:
            return death.get(pid, now) > t
        return base(pid, t)
    return alive


def attribute(lines: list[dict], now: float, hours: float = 24.0, limit: int | None = None,
              holders: str = "last line") -> dict:
    """Every stretch of the last `hours` in which GPUs were free (cap minus held) while a want waited, with the want,
    decide()'s reason as the log stood then, and a cause (CAUSES); GPU-hours per cause; the fix that covers each.
    Replayed from the log: the state between two lines is what decide() saw. The log has no death times, so a holder
    that never released is taken to end at its last line (holders="last line": the most idle) or as late as the lease
    system's own grants allow (holders="latest": the least); attribution_range() gives both."""
    given = limit
    limit = gpu_lease.cap() if limit is None else limit
    t0 = now - hours * 3600
    rows = sorted(((t, i, r) for i, r in enumerate(lines) if (t := _t(r)) is not None), key=lambda x: (x[0], x[1]))
    alive = _alive_at(lines, now)
    caps = cap_history(lines, alive) if given is None else [(0.0, given)]  # a cap given is the cap throughout

    def cap_at(t: float) -> int:
        return next((c for t1, c in reversed(caps) if t1 <= t), caps[0][1] if caps else limit)
    if holders == "latest":
        alive = _alive_latest(lines, now, cap_at)
    starts: dict = {}
    for t, _i, r in rows:
        if r.get("op") == "want":
            starts.setdefault(r["id"], (t, gpu_lease.class_of(r)))
    cuts = {t for t, _i, _r in rows if t0 <= t <= now} | {t0, now}
    for t, c in starts.values():  # a want starts reserving once it has waited its class's reserve time
        res = gpu_lease.RESERVE_AFTER_S.get(c)
        if res is not None and t0 <= t + res <= now:
            cuts.add(t + res)
    for t, _i, r in rows:  # a grantable want counts as a quiet period for one poll, then as its caller's hold
        if r.get("op") in ("release", "unwant") and t0 <= t + POLL_S <= now:
            cuts.add(t + POLL_S)
    cuts = sorted(cuts)
    short: dict[str, list[float]] = {}
    acq_t = {r["id"]: t for t, _i, r in rows if r.get("op") == "acquire"}
    labels = {r["id"]: r.get("label") for _t0, _i, r in rows if r.get("op") == "acquire"}
    for t, _i, r in rows:
        if r.get("op") == "release" and r["id"] in acq_t and t - acq_t[r["id"]] < 180:
            short.setdefault(labels.get(r["id"]), []).append(t)
    k, prefix = 0, []
    _grantable_since.clear()
    kept = keeper_stretches(lines)
    held: dict[str, float] = {}
    windows: list[dict] = []
    totals: dict[str, float] = {}
    real_alive = gpu_lease._alive
    try:
        for a, b in zip(cuts, cuts[1:]):
            while k < len(rows) and rows[k][0] <= a:
                prefix.append(rows[k][2])
                k += 1
            gpu_lease._alive = lambda pid, _a=a: alive(pid, _a)  # noqa: E731 - the replay's own clock
            active = gpu_lease._active(prefix)
            used = sum(int(v.get("gpus") or 0) for v in active.values())
            lim = cap_at(a)
            free = lim - used
            q = [w for w in gpu_lease.queue(prefix, a) if w["op"] == "want"]
            if not q:
                continue
            for lid, v in active.items():  # held, not free: a lease whose job's apps had stopped
                if lid in kept and kept[lid][0] <= a:
                    gh = int(v.get("gpus") or 0) * (b - a) / 3600
                    held[lid] = held.get(lid, 0.0) + gh
            if free <= 0:
                continue
            cause, who, why = _cause(prefix, q, free, lim, a, short, acq_t, rows)
            parts = [(cause, a, b, why)]
            if cause == "quiet period":  # one poll's worth is the poll; the rest of the stretch is the caller's
                first = _grantable_since.get(who.get("id"), a)
                if b > first + POLL_S:
                    mid = max(a, first + POLL_S)
                    parts = [("quiet period", a, mid, why),
                             ("grantable, not taken", mid, b, "grantable for more than a poll, not taken")]
            for cause, a, b, why in parts:
                if b <= a:
                    continue
                gh = free * (b - a) / 3600
                totals[cause] = totals.get(cause, 0.0) + gh
                last = windows[-1] if windows else None
                if last and last["cause"] == cause and last["want"] == who.get("label") and abs(last["_end"] - a) < 1e-6:
                    last["_end"], last["gpu_hours"] = b, last["gpu_hours"] + gh
                    last["free_max"] = max(last["free_max"], free)
                else:
                    windows.append({"start": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(a)), "_start": a,
                                    "_end": b, "free_max": free, "cause": cause, "want": who.get("label"),
                                    "want_gpus": who.get("gpus"), "want_class": who.get("class"), "decide": why,
                                    "gpu_hours": gh, "waiting": len(q), "cap": lim})
            continue
    finally:
        gpu_lease._alive = real_alive
    for w in windows:
        w["minutes"] = round((w.pop("_end") - w.pop("_start")) / 60, 2)
        w["gpu_hours"] = round(w["gpu_hours"], 4)
    total = sum(totals.values())
    keepers = [{"lease": lid, "label": labels.get(lid), "gpu_hours": round(gh, 4), "from": time.strftime(
        "%Y-%m-%dT%H:%M:%S", time.localtime(kept[lid][0])), "measured": kept[lid][1], "why": kept[lid][2]}
        for lid, gh in sorted(held.items(), key=lambda kv: -kv[1])]
    return {"hours": hours, "cap": [{"from": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(t)) if t else
                                     "the log's start", "cap": c} for t, c in caps], "idle_gpu_hours_while_wants_waited": round(total, 3),
            "held_by_a_stopped_apps_keeper": {
                "gpu_hours": round(sum(held.values()), 4), "leases": keepers, "what": KEEPER_WHAT, "fix": KEEPER_FIX},
            "by_cause": {c: {"gpu_hours": round(v, 3), "share": round(v / total, 3) if total else None,
                             "what": CAUSES[c], "fix": FIXES[c]}
                         for c, v in sorted(totals.items(), key=lambda kv: -kv[1])},
            "windows": sorted(windows, key=lambda w: -w["gpu_hours"])[:200], "windows_count": len(windows),
            "assumptions": "the cap: as each acquire's decision records it (from 2026-12-04); before that, the operator "
                           "settings' value from its last change on, and before that change the most GPUs held at "
                           "once at least 10 times (cap_history). A pid lived until its last sign of life (its lines, "
                           "its leases' releases) unless alive now"}


KEEPER_WHAT = ("GPUs held, not free, while a want waited: a lease kept after every app of its job had stopped (from "
               "the app's stop as Modal reported it, when the release records it; from the acquire, an upper bound, when "
               "the release only says so)")
KEEPER_FIX = ("keeper by id (2026-12-04 00:4x: a keeper judges its own app ids, never same-named apps) and the keeper's "
              "release now records when its apps stopped (arc/remote_end.release_note), so this is measured from now on")
STOPPED = re.compile(r"(stopped on Modal|apps? (?:had |have |has )?stopped|its keeper)", re.I)


def keeper_stretches(lines: list[dict]) -> dict[str, tuple[float, bool, str]]:
    """{lease: (from, measured, why)} for every release that says its job's apps had stopped: from `app_stopped_at` (the
    keeper's release records it, arc/remote_end.release_note), else from the lease's first acquire (an upper bound)."""
    acq: dict[str, float] = {}
    out: dict[str, tuple[float, bool, str]] = {}
    for rec in lines:
        t = _t(rec)
        if t is None:
            continue
        if rec.get("op") == "acquire":
            acq.setdefault(rec.get("id"), t)
        elif rec.get("op") == "release" and (rec.get("app_stopped_at") or STOPPED.search(str(rec.get("why") or ""))):
            at = _t({"t": rec["app_stopped_at"]}) if rec.get("app_stopped_at") else None
            start = at if at is not None else acq.get(rec.get("id"))
            if start is not None:
                out[rec["id"]] = (start, at is not None, str(rec.get("why") or "")[:200])
    return out


def attribution_range(lines: list[dict], now: float, hours: float = 24.0, limit: int | None = None) -> dict:
    """The attribution both ways the log allows (see attribute): `most` with holders that never released ending at their
    last line, `least` with them held as long as the grants allow; per cause, the range."""
    most = attribute(lines, now, hours, limit)
    least = attribute(lines, now, hours, limit, holders="latest")
    causes = sorted(set(most["by_cause"]) | set(least["by_cause"]),
                    key=lambda c: -(most["by_cause"].get(c) or {}).get("gpu_hours", 0.0))
    return {**most, "holders": "a holder that never released ends at its last line (the most idle); `range` gives the "
                               "least, with such holders kept as long as the lease system's own grants allow",
            "range": {"idle_gpu_hours_while_wants_waited": [least["idle_gpu_hours_while_wants_waited"],
                                                             most["idle_gpu_hours_while_wants_waited"]],
                      "by_cause": {c: [(least["by_cause"].get(c) or {}).get("gpu_hours", 0.0),
                                       (most["by_cause"].get(c) or {}).get("gpu_hours", 0.0)] for c in causes}}}


_grantable_since: dict = {}  # per want: when it became grantable in the replay (reset by attribute())
_GAP_S: dict = {}


def _cause(prefix: list[dict], q: list[dict], free: int, limit: int, a: float, short: dict, acq_t: dict, rows) -> tuple:
    last_rel = next((r for t, _i, r in reversed(rows) if t <= a and r.get("op") == "release"), None)
    if last_rel is not None:
        lt = _t(last_rel)
        lab = next((r.get("label") for _t1, _i, r in rows if r.get("op") == "acquire" and r["id"] == last_rel["id"]), None)
        recent = [x for x in short.get(lab, []) if a - 3600 <= x <= a]
        if lt is not None and a - lt <= 300 and len(recent) >= 3 and last_rel["id"] in acq_t \
                and lt - acq_t[last_rel["id"]] < 180:
            return "crash-looping container", {"label": lab}, "the GPU came back from a lease of under 3 minutes"
    fits = [w for w in q if w["gpus"] <= free]
    if not fits:
        w = q[0]
        return "no waiting want fits", w, f"{free} GPU(s) free; the smallest want needs {min(x['gpus'] for x in q)}"
    for w in q:
        if w["gpus"] > free:
            continue
        ok, why = gpu_lease.decide(prefix, {"id": w["id"], "gpus": w["gpus"], "class": w["class"],
                                            "place": w.get("place")}, limit, a)
        if ok:
            first = _grantable_since.setdefault(w["id"], a)
            if w["held"]:
                return "caller hold", w, "grantable, held back by its caller"
            if a - first >= _GAP_S.get(w["id"], POLL_S):
                return "grantable, not taken", w, f"grantable for {(a - first) / 60:.1f} min"
            return "quiet period", w, "grantable at its next poll"
        _grantable_since.pop(w["id"], None)
        reserving = [b for b in why.get("blocking") or [] if "reserves the free GPUs" in str(b.get("why"))]
        if reserving:
            return "a large want's reservation", w, reserving[0]["why"]
        return "the queue's own rule", w, why.get("why")
    return "the queue's own rule", fits[0], "no want that fits was grantable"
