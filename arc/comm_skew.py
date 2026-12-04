"""Collectives split into transfer and waiting for the slowest rank (stage v3: the lead, 2026-12-03, from the v2 lane's
DeepSeek ranking, whose #1 site is the MoE all-reduce and whose prompt-chunk all-to-all looked like waiting on ranks).

Pure: reads the profile recorder's raw per-rank recordings of one window (prof_<k>_rank<r>.json.gz: kernels [start_ns,
dur_ns, name index, stream, ...], names; one machine, one host clock) and matches the i-th launch of each collective
kernel across the ranks. A collective cannot finish before its last rank arrives, and the ranks finish it together, so for each instance and rank:
  transfer = the instance's shortest duration over the ranks (the last rank to arrive waited for nobody)
  wait     = this rank's duration - that shortest one (time inside the kernel spent waiting for the slowest rank)
This needs no common clock (each process's profiler has its own time base; on DeepSeek B-1 they disagree by about as
much as one collective lasts).
and the ranks' arrival skew comes from the work before the collective, which split() already reports per rank by group
(an expert group that is slower on one rank makes the others wait). The spread of the instances' ends across ranks is
the clock's error bound for the split.

    python -m arc.comm_skew <folder with prof_<k>_rank*.json.gz> <k> [steps]
"""
from __future__ import annotations

import gzip
import json
import re
import statistics
import sys
from pathlib import Path

# a dispatch or combine is a collective only as an all-to-all's (TensorRT-LLM's moeA2ADispatch/Combine, DeepEP): a local
# kernel named *_combine (DeepSeek's _k1_combine merges split-KV partials on one GPU) is compute
COLLECTIVE = re.compile(r"nccl|all_?reduce|all_?to_?all|reduce_?scatter|all_?gather|a2a\w*(dispatch|combine|sanitize)|"
                        r"deep_?ep|custom_ar|cross_device|one_?shot|two_?shot", re.I)


def load(folder: Path, k: int) -> dict[int, dict]:
    out = {}
    for f in sorted(Path(folder).glob(f"prof_{k}_rank*.json.gz")):
        out[int(re.search(r"rank(\d+)", f.name).group(1))] = json.loads(gzip.decompress(f.read_bytes()))
    return out


def instances(rec: dict, trim_before_ns: int | None = None) -> dict[str, list[tuple[int, int]]]:
    """Each collective kernel name's launches in start order: [(start_ns, end_ns)]."""
    names, out = rec["names"], {}
    for start, dur, idx, *_ in sorted(rec["kernels"]):
        if trim_before_ns is not None and start < trim_before_ns:
            continue
        n = names[idx]
        if COLLECTIVE.search(n):
            out.setdefault(n, []).append((start, start + dur))
    return out


def offsets(per: dict[int, dict], ranks: list[int]) -> dict[int, int]:
    """Each rank's clock offset from the first rank (ns): the median difference of the ends of the same collective
    instance (the ranks of one collective finish together; each process's profiler has its own time base, measured
    140 us apart on DeepSeek B-1 before this correction)."""
    names = [n for n in per[ranks[0]] if all(len(per[r].get(n, [])) == len(per[ranks[0]][n]) for r in ranks)]
    if not names:
        return {r: 0 for r in ranks}
    ref = max(names, key=lambda n: len(per[ranks[0]][n]))
    out = {}
    for r in ranks:
        d = [b[1] - a[1] for a, b in zip(per[ranks[0]][ref], per[r][ref])]
        out[r] = int(statistics.median(d)) if d else 0
    return out


def split(recs: dict[int, dict], steps: float, trim_before_ns: int | None = None) -> dict:
    """Per collective name and rank, per step: wait (for the slowest rank, at most the kernel's own time), transfer, and
    the instances matched; who arrives last most often; the clock offsets used and what is left of the ends' spread
    after them (the split's error bound)."""
    per = {r: instances(rec, trim_before_ns) for r, rec in recs.items()}
    ranks = sorted(per)
    off = offsets(per, ranks)
    per = {r: {n: [(s - off[r], e - off[r]) for s, e in v] for n, v in p.items()} for r, p in per.items()}
    out, end_spread = {}, []
    for name in sorted({n for p in per.values() for n in p}):
        lists = [per[r].get(name, []) for r in ranks]
        n = min(len(x) for x in lists)
        if n == 0:
            continue
        wait = {r: 0 for r in ranks}
        xfer = {r: 0 for r in ranks}
        last = {r: 0 for r in ranks}
        for i in range(n):
            starts = [lists[j][i][0] for j in range(len(ranks))]
            ends = [lists[j][i][1] for j in range(len(ranks))]
            durs = [e - s for s, e in zip(starts, ends)]
            end_spread.append(max(ends) - min(ends))
            # no clock needed: the rank that arrived last waited least, so the shortest duration of the instance is its
            # transfer, and each rank's time above it is waiting (cross-process clocks are off by about as much as one
            # collective lasts on DeepSeek B-1: 155 us after the median offset, against about 105 us per all-reduce)
            shortest = min(durs)
            last[ranks[durs.index(shortest)]] += 1
            for j, r in enumerate(ranks):
                wait[r] += durs[j] - shortest
                xfer[r] += shortest
        ms = lambda ns: round(ns / 1e6 / steps, 4)  # noqa: E731
        out[name] = {"instances": n, "unmatched": [len(x) - n for x in lists],
                     "per_rank": {r: {"wait_ms": ms(wait[r]), "transfer_ms": ms(xfer[r])} for r in ranks},
                     "arrived_last": last}
    return {"collectives": out, "ranks": ranks, "steps": steps, "clock_offsets_us": {r: round(v / 1e3, 1) for r, v in off.items()},
            "clock_bound_us": round(statistics.median(end_spread) / 1e3, 2) if end_spread else None}


def totals(res: dict) -> dict:
    """Per rank, summed over the collectives: wait and transfer ms per step, and the share that is waiting."""
    out = {}
    for r in res["ranks"]:
        w = sum(c["per_rank"][r]["wait_ms"] for c in res["collectives"].values())
        x = sum(c["per_rank"][r]["transfer_ms"] for c in res["collectives"].values())
        out[r] = {"wait_ms": round(w, 3), "transfer_ms": round(x, 3), "wait_share": round(w / (w + x), 3) if w + x else None}
    return out


def main(argv: list[str] | None = None) -> int:
    a = argv if argv is not None else sys.argv[1:]
    folder, k = Path(a[0]), int(a[1])
    recs = load(folder, k)
    meta = folder / f"meta_{k}.json"
    m = json.loads(meta.read_text()) if meta.exists() else {}
    steps = float(a[2]) if len(a) > 2 else float(m.get("steps") or 1)
    res = split(recs, steps, m.get("trim_before_ns"))
    print(json.dumps({"totals": totals(res), **res}, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
