"""Comm accounting for one recorded window of a multi-GPU engine (any model): every collective, from all ranks' kernel
timelines, as time per step and as seconds per hour lost (the owner, 2026-12-04: "the profiling should also exhibit a
lot of the qualities about collective communication").

Input: the profile recorder's per-rank recordings of one window (infra/launcher/profile_recorder.py: kernels
[start_ns, dur_ns, name index, stream, ...], names; one machine). Each process's profiler has its own time base, so
nothing here compares clocks across ranks: arc/comm_skew.py's rule splits each instance into transfer (its shortest
duration over the ranks: the last rank to arrive waited for nobody) and waiting (each rank's time above it); a rank's
compute before an instance is its own busy time since its previous collective ended (durations, no clock).

Per collective kernel name, per step:
  calls, transfer_ms, wait_ms (per rank), exposed_ms / hidden_ms per rank (the collective's time with no compute kernel
  running on another stream of that rank, and with one), compute_before_ms (per rank), skew_ms (sum over instances of
  max - mean of the ranks' compute before: what a perfectly balanced split of the same work would take off the step);
  with message bytes (a caller's `bytes_per_call`, e.g. from the tracer's shapes): bus bandwidth achieved
  (NCCL's convention: all-reduce 2(n-1)/n, all-gather, reduce-scatter and all-to-all (n-1)/n of the message per
  rank) against the probed peak, and the transfer's floor (bytes over the peak, or the probed latency, whichever is
  larger).
Per step, summed: skew_ms, exposed_transfer_ms (transfer not hidden under compute, mean over ranks) and
under_bandwidth_ms (exposed transfer above its floor; needs bytes). With a regime's weight and step wall time, each as
seconds per hour of traffic (the kernel loop's unit: weight x 3600 x ms / wall_ms).

Collectives that overlap on a rank (the profiling lane, 2026-12-04: DeepSeek's PDL-launched a2a sanitize starts inside
its dispatch and absorbs the same wait) are counted once in the step totals and by_kind: per kind, each rank's time in
that kind is the union of its collectives' intervals; the kind's transfer is the shortest such union over the ranks and
each rank's wait its union above it, the exposed transfer each rank's union not covered by compute, less its wait. Per
name rows stay as measured, with `overlapped_ms`: each rank's time of that name inside an earlier collective of its kind.
"""
from __future__ import annotations

import bisect
import re
import statistics

try:  # inside the engine image the module sits beside this one (infra/launcher/resin_app.py LIB)
    import comm_skew as cs  # type: ignore[import-not-found]
except ImportError:
    from arc import comm_skew as cs

HOUR = 3600.0
KINDS = (("all_to_all", re.compile(r"all_?to_?all|a2a|deep_?ep", re.I)),
         ("all_reduce", re.compile(r"all_?reduce|cross_device|one_?shot|two_?shot|custom_ar|lamport", re.I)),
         ("all_gather", re.compile(r"all_?gather", re.I)),
         ("reduce_scatter", re.compile(r"reduce_?scatter", re.I)))
BUS_FACTOR = {"all_reduce": lambda n: 2 * (n - 1) / n, "all_gather": lambda n: (n - 1) / n,
              "reduce_scatter": lambda n: (n - 1) / n, "all_to_all": lambda n: (n - 1) / n}
PROBE_GBS = {"all_reduce": "allreduce_gbs", "all_to_all": "alltoall_gbs", "all_gather": "allgather_gbs",
             "reduce_scatter": "allgather_gbs"}
# the latency term of a floor: one call inside a CUDA graph (as an engine's decode step runs it); the probe's Python-launched
# latency (allreduce_us) carries the host's launch time and is no floor for a kernel in a graph
PROBE_US = {"all_reduce": "allreduce_graph_us", "all_to_all": "alltoall_graph_us"}


def kind_of(name: str) -> str:
    for k, rx in KINDS:
        if rx.search(name):
            return k
    return "other"


def _intervals(rec: dict, trim: int | None) -> tuple[list, list]:
    """(collective kernels [(start, end, name)], compute kernels [(start, end)]) of one rank, in start order."""
    names, coll, comp = rec["names"], [], []
    for start, dur, idx, *_ in sorted(rec["kernels"]):
        if dur < 0 or (trim is not None and start < trim):
            continue
        n = names[idx]
        (coll.append((start, start + dur, n)) if cs.COLLECTIVE.search(n) else comp.append((start, start + dur)))
    return coll, comp


class _Union:
    """The union of one rank's compute intervals, for "how much of [s, e) is covered" in O(log n): merged, sorted,
    with the covered length before each piece (a window holds 10^5 kernels and 10^3 collectives per rank)."""

    def __init__(self, comp: list) -> None:
        self.starts, self.ends, self.before = [], [], []
        total = 0
        for a, b in sorted(comp):
            if self.ends and a <= self.ends[-1]:
                if b > self.ends[-1]:
                    total += b - self.ends[-1]
                    self.ends[-1] = b
                continue
            self.starts.append(a)
            self.ends.append(b)
            self.before.append(total)
            total += b - a

    def below(self, x: int) -> int:
        """ns of the union before time x."""
        j = bisect.bisect_right(self.starts, x) - 1
        if j < 0:
            return 0
        return self.before[j] + min(x, self.ends[j]) - self.starts[j]

    def covered(self, s: int, e: int) -> int:
        return max(0, self.below(e) - self.below(s)) if e > s else 0


def account(recs: dict[int, dict], steps: float, trim_before_ns: int | None = None, probe: dict | None = None,
            bytes_per_call: dict[str, float] | None = None, weight: float | None = None,
            wall_ms: float | None = None) -> dict:
    """The window's comm accounting (module doc). `probe`: arc.hwprofile quantities (allreduce_gbs, alltoall_gbs,
    allgather_gbs, allreduce_graph_us, alltoall_graph_us); `bytes_per_call`: {collective kernel name or kind: message bytes per
    rank per call}; `weight`, `wall_ms`: the regime's traffic weight and step time, for seconds per hour."""
    ranks = sorted(recs)
    world = len(ranks)
    if world < 2 or not steps:
        return {"error": "comm accounting needs at least two ranks' recordings and a step count"}
    probe, bytes_per_call = probe or {}, bytes_per_call or {}
    base = cs.split(recs, steps, trim_before_ns)  # transfer and wait per name and rank (no common clock)
    per = {r: _intervals(recs[r], trim_before_ns) for r in ranks}
    seq = {r: {} for r in ranks}  # rank -> name -> [(start, end, compute before, exposed, overlapped)]
    kind_union = {r: {} for r in ranks}  # rank -> kind -> (union ns, union not covered by compute ns)
    for r in ranks:
        coll, comp = per[r]
        u = _Union(comp)
        prev_end = comp[0][0] if comp else (coll[0][0] if coll else 0)
        kind_end: dict[str, int] = {}
        for s, e, n in coll:
            k = kind_of(n)
            inside = max(0, min(e, kind_end.get(k, s)) - s)  # this kernel's time inside an earlier one of its kind
            seq[r].setdefault(n, []).append((s, e, u.covered(prev_end, s), (e - s) - u.covered(s, e), inside))
            if e > s + inside:  # the part past the kind's union so far
                a = s + inside
                tot_ns, exp_ns = kind_union[r].get(k, (0, 0))
                kind_union[r][k] = (tot_ns + e - a, exp_ns + (e - a) - u.covered(a, e))
            kind_end[k] = max(kind_end.get(k, e), e)
            prev_end = max(prev_end, e)
    ms = lambda ns: ns / 1e6 / steps  # noqa: E731
    out, tot = {}, {"skew_ms": 0.0, "exposed_transfer_ms": 0.0, "transfer_ms": 0.0, "wait_ms": 0.0,
                    "under_bandwidth_ms": 0.0, "comm_ms": 0.0}
    known_floor = True
    for name, b in base["collectives"].items():
        k = kind_of(name)
        n_inst = b["instances"]
        lists = [seq[r].get(name, [])[:n_inst] for r in ranks]
        if any(len(x) < n_inst for x in lists):
            continue
        skew = sum(max(x[i][2] for x in lists) - statistics.mean(x[i][2] for x in lists) for i in range(n_inst))
        exposed = {r: ms(sum(x[3] for x in seq[r][name][:n_inst])) for r in ranks}
        dur = {r: ms(sum(x[1] - x[0] for x in seq[r][name][:n_inst])) for r in ranks}
        transfer = statistics.mean(b["per_rank"][r]["transfer_ms"] for r in ranks)
        wait = {r: b["per_rank"][r]["wait_ms"] for r in ranks}
        # the exposed share of the transfer: a rank's exposed time beyond its wait (the wait is skew's, not the link's)
        exp_xfer = statistics.mean(max(0.0, min(transfer, exposed[r] - wait[r])) for r in ranks)
        row = {"kind": k, "instances": n_inst, "calls_per_step": round(n_inst / steps, 3),
               "transfer_ms": round(transfer, 4), "wait_ms": {r: round(v, 4) for r, v in wait.items()},
               "duration_ms": {r: round(v, 4) for r, v in dur.items()},
               "exposed_ms": {r: round(v, 4) for r, v in exposed.items()},
               "hidden_ms": {r: round(max(0.0, dur[r] - exposed[r]), 4) for r in ranks},
               "compute_before_ms": {r: round(ms(sum(x[2] for x in seq[r][name][:n_inst])), 4) for r in ranks},
               "overlapped_ms": {r: round(ms(sum(x[4] for x in seq[r][name][:n_inst])), 4) for r in ranks},
               "skew_ms": round(ms(skew), 4), "exposed_transfer_ms": round(exp_xfer, 4)}
        nbytes = bytes_per_call.get(name, bytes_per_call.get(k))
        peak = probe.get(PROBE_GBS.get(k, ""))
        if nbytes and k in BUS_FACTOR:
            bus_bytes = nbytes * BUS_FACTOR[k](world)
            per_call_ms = transfer / (n_inst / steps)
            row.update(bytes_per_call=nbytes, bus_gbs=round(bus_bytes / (per_call_ms * 1e-3) / 1e9, 2) if per_call_ms else None)
            if peak:
                floor_call = max(bus_bytes / (peak * 1e9) * 1e3, (probe.get(PROBE_US.get(k, "")) or 0.0) / 1e3)
                row.update(peak_gbs=peak, floor_ms=round(floor_call * n_inst / steps, 4),
                           under_bandwidth_ms=round(max(0.0, exp_xfer - min(exp_xfer, floor_call * n_inst / steps)), 4))
                tot["under_bandwidth_ms"] += row["under_bandwidth_ms"]
            else:
                known_floor = False
        else:
            known_floor = False
        tot["skew_ms"] += row["skew_ms"]
        row["_exp_xfer"], row["_wait"], row["_dur"] = exp_xfer, statistics.mean(wait.values()), statistics.mean(dur.values())
        out[name] = row
    # transfer, wait, exposure and time in comm per kind from each rank's union of that kind's intervals (module doc)
    by_kind = {}
    for k in sorted({r["kind"] for r in out.values()}):
        both = {r: kind_union[r].get(k, (0, 0)) for r in ranks}
        union = {r: ms(v[0]) for r, v in both.items()}
        transfer = min(union.values())
        wait = {r: union[r] - transfer for r in ranks}
        exp_xfer = statistics.mean(max(0.0, min(transfer, ms(both[r][1]) - wait[r])) for r in ranks)
        rows = [r for r in out.values() if r["kind"] == k]
        overlapped = {r: round(sum(x["overlapped_ms"][r] for x in rows), 4) for r in ranks}
        if not any(overlapped.values()):  # nothing counted twice: the instance-matched split is the finer one
            transfer = sum(x["transfer_ms"] for x in rows)
            wait = {r: sum(x["wait_ms"][r] for x in rows) for r in ranks}
            exp_xfer = sum(x["_exp_xfer"] for x in rows)
        by_kind[k] = {"skew_ms": round(sum(r["skew_ms"] for r in rows), 4), "exposed_transfer_ms": round(exp_xfer, 4),
                      "transfer_ms": round(transfer, 4), "wait_ms": {r: round(v, 4) for r, v in wait.items()},
                      "comm_ms": {r: round(v, 4) for r, v in union.items()}, "overlapped_ms": overlapped,
                      "counted": "rank union (overlapping collectives counted once)" if any(overlapped.values())
                      else "per instance"}
        tot["exposed_transfer_ms"] += exp_xfer
        tot["transfer_ms"] += transfer
        tot["wait_ms"] += statistics.mean(wait.values())
        tot["comm_ms"] += statistics.mean(union.values())
    for row in out.values():
        for key in ("_exp_xfer", "_wait", "_dur"):
            row.pop(key, None)
    tot = {key: round(v, 4) for key, v in tot.items()}
    res = {"world": world, "steps": steps, "collectives": out, "per_step": tot,
           "under_bandwidth": "measured" if known_floor else "not measured for every collective: message bytes or the probed peak missing",
           "clock_bound_us": base.get("clock_bound_us"), "by_kind": by_kind}
    if weight is not None and wall_ms:
        res["lost_s_per_h"] = {"skew": round(weight * HOUR * tot["skew_ms"] / wall_ms, 2),
                               "exposed_transfer": round(weight * HOUR * tot["exposed_transfer_ms"] / wall_ms, 2),
                               "under_bandwidth": round(weight * HOUR * tot["under_bandwidth_ms"] / wall_ms, 2)}
    return res
