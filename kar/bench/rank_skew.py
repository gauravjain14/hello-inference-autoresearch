"""Per-rank skew around the MoE all-to-all in one prompt step (docs/v2_deepseek.md section 13), from the profile job's
per-rank recordings (infra/launcher/profile_recorder.py: prof_<window>_rank<r>.json.gz, kernels as [start_ns,
duration_ns, name index, stream, ...] on one host clock).

For each window and each MoE layer (the i-th all-to-all dispatch on every rank):
- arrival: when each rank's dispatch starts; spread = last arrival - first;
- work before: a rank's GPU time from the end of its previous combine (or the window's first kernel) to its dispatch,
  by kernel group (attention, indexer, gemm, hyper-connections, collective, other);
- transport: from the last rank's arrival to the end of the slowest rank's sanitize (the all-to-all's own time);
- experts: a rank's GPU time between its sanitize and its combine (its local experts' work), and its combine's length.

    python kar/bench/rank_skew.py FOLDER [--out FILE]
"""
from __future__ import annotations

import argparse
import gzip
import json
import re
import statistics as st
from collections import defaultdict
from pathlib import Path

DISPATCH, SANITIZE, COMBINE = "moeA2ADispatch", "moeA2ASanitizeExpertIds", "moeA2ACombine"
GROUPS = (("attention", r"sparse_attn|k1_|_k1|flash|mla|attn"), ("indexer", r"indexer|mqa_logits|topk|_mask_candidates"),
          ("hyper-connections", r"_hc_|mhc|hc_transition"), ("experts", r"humming|moe_fused|_plan_expert|route"),
          ("collective", r"nccl|allGather|AllReduce|moeA2A"), ("gemm", r"gemm|nvjet|cutlass|block32|cublas"))


def group(name: str) -> str:
    for g, rx in GROUPS:
        if re.search(rx, name, re.I):
            return g
    return "other"


def load(path: Path) -> dict:
    d = json.load(gzip.open(path))
    names = d["names"]
    ks = sorted(([int(k[0]), int(k[1]), names[int(k[2])]] for k in d["kernels"]), key=lambda k: k[0])
    return {"rank": int(d["rank"]), "window": int(d["window"]), "kernels": ks}


def busy(ks: list, lo: int, hi: int) -> dict:
    """GPU time by group of the kernels that start in [lo, hi), overlap between streams merged within a group."""
    out: dict = defaultdict(float)
    for s, dur, n in ks:
        if lo <= s < hi:
            out[group(n)] += min(dur, hi - s) / 1e6
    return dict(out)


def window(recs: list[dict]) -> dict:
    by = {r["rank"]: r["kernels"] for r in recs}
    ranks = sorted(by)
    find = {r: {x: [k for k in by[r] if x in k[2]] for x in (DISPATCH, SANITIZE, COMBINE)} for r in ranks}
    n = min(len(find[r][DISPATCH]) for r in ranks)
    if not n or len({len(find[r][DISPATCH]) for r in ranks}) != 1:
        return {"error": f"dispatch counts differ or are zero: {[len(find[r][DISPATCH]) for r in ranks]}"}
    layers = []
    prev_end = {r: by[r][0][0] for r in ranks}
    for i in range(n):
        arr = {r: find[r][DISPATCH][i][0] for r in ranks}
        san = {r: (find[r][SANITIZE][i] if i < len(find[r][SANITIZE]) else find[r][DISPATCH][i]) for r in ranks}
        san_end = {r: san[r][0] + san[r][1] for r in ranks}
        comb = {r: find[r][COMBINE][i] if i < len(find[r][COMBINE]) else None for r in ranks}
        last = max(arr.values())
        before = {r: busy(by[r], prev_end[r], arr[r]) for r in ranks}
        layers.append({
            "spread_ms": (last - min(arr.values())) / 1e6,
            "last_rank": max(arr, key=arr.get), "first_rank": min(arr, key=arr.get),
            "transport_ms": (max(san_end.values()) - last) / 1e6,
            "before_ms": {r: round(sum(before[r].values()), 4) for r in ranks},
            "before_by_group": before,
            "experts_ms": {r: (busy(by[r], san_end[r], comb[r][0]).get("experts", 0.0) if comb[r] else None) for r in ranks},
            "combine_ms": {r: (comb[r][1] / 1e6 if comb[r] else None) for r in ranks},
            "dispatch_sanitize_ms": {r: (san_end[r] - arr[r]) / 1e6 for r in ranks},
        })
        prev_end = {r: (comb[r][0] + comb[r][1]) if comb[r] else san_end[r] for r in ranks}
    wall = {r: (by[r][-1][0] + by[r][-1][1] - by[r][0][0]) / 1e6 for r in ranks}
    tot = lambda key: {r: round(sum((L[key][r] or 0.0) for L in layers), 3) for r in ranks}  # noqa: E731
    before_groups = {r: {g: round(sum(L["before_by_group"][r].get(g, 0.0) for L in layers), 3) for g, _ in (*GROUPS, ("other", ""))}
                     for r in ranks}
    return {
        "layers": n, "wall_ms": {r: round(w, 3) for r, w in wall.items()},
        "spread_ms_sum": round(sum(L["spread_ms"] for L in layers), 3),
        "spread_ms_median_per_layer": round(st.median(L["spread_ms"] for L in layers), 4),
        "last_rank_count": {r: sum(1 for L in layers if L["last_rank"] == r) for r in ranks},
        "transport_ms_sum": round(sum(L["transport_ms"] for L in layers), 3),
        "dispatch_sanitize_ms_sum": tot("dispatch_sanitize_ms"), "before_ms_sum": tot("before_ms"),
        "experts_ms_sum": tot("experts_ms"), "combine_ms_sum": tot("combine_ms"), "before_by_group": before_groups,
    }


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", type=Path)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args(argv)
    by_window = defaultdict(list)
    for f in sorted(a.folder.glob("prof_*_rank*.json.gz")):
        r = load(f)
        by_window[r["window"]].append(r)
    res = {w: window(recs) for w, recs in sorted(by_window.items())}
    text = json.dumps(res, indent=1, default=str)
    if a.out:
        a.out.write_text(text + "\n")
    print(json.dumps({w: {k: v for k, v in r.items() if k != "before_by_group"} for w, r in res.items()}, indent=1)[:6000])


if __name__ == "__main__":
    main()
