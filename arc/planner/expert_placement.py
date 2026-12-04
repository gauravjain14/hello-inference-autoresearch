"""Hot-expert replication from measured routing counts (lever (b) of DeepSeek's decode skew: the waiting at each MoE
all-reduce is 94-98% the expert GEMMs of the rank whose shard drew the most work, KB
dsv41/h200x4/decode/allreduce-skew-is-expert-imbalance).

Input: one regime's counts [layers][experts] (infra/launcher/route_counts.py, result.step.route_counts.by_regime), the
experts' contiguous shards over `ranks` (expert e on rank e * ranks // experts), and a budget of replica slots per rank
per layer. Per layer, greedily: the most loaded rank's hottest expert not yet replicated gets a replica on the least
loaded rank, and its routes split evenly between its copies (the engine sends each route to one copy); repeat while it
lowers the layer's maximum and the slots last.

Output per layer: the replicas (expert, to rank), the rank loads before and after, and the load imbalance before and
after (max - mean, in routes). The skew it predicts scales the measured skew by the ratio of summed imbalances, which
assumes a rank's expert time follows its routes: true in the aggregate over a regime's steps, not step by step (the
per-step part is routing noise that no static placement removes).
"""
from __future__ import annotations


def shard_of(expert: int, experts: int, ranks: int) -> int:
    return expert * ranks // experts


def plan_layer(counts: list[int], ranks: int, slots: int) -> dict:
    experts = len(counts)
    load = [0.0] * ranks
    owners: dict[int, list[int]] = {}
    for e, c in enumerate(counts):
        r = shard_of(e, experts, ranks)
        load[r] += c
        owners[e] = [r]
    before = list(load)
    used = [0] * ranks
    replicas = []
    while True:
        hi = max(range(ranks), key=lambda r: load[r])
        lo = min((r for r in range(ranks) if used[r] < slots), key=lambda r: load[r], default=None)
        if lo is None or lo == hi:
            break
        cands = [e for e, own in owners.items() if hi in own and lo not in own and counts[e] > 0]
        if not cands:
            break
        e = max(cands, key=lambda x: counts[x] / len(owners[x]))
        share = counts[e] / len(owners[e])
        new_share = counts[e] / (len(owners[e]) + 1)
        trial = list(load)
        for r in owners[e]:
            trial[r] -= share - new_share
        trial[lo] += new_share
        if max(trial) >= max(load):
            break
        load = trial
        owners[e].append(lo)
        used[lo] += 1
        replicas.append({"expert": e, "to_rank": lo, "copies": len(owners[e])})
    mean = sum(before) / ranks
    return {"replicas": replicas, "load_before": before, "load_after": load,
            "imbalance_before": max(before) - mean, "imbalance_after": max(load) - mean}


def plan(counts: list[list[int]], ranks: int = 4, slots: int = 4, measured_skew_ms: float | None = None) -> dict:
    """Every layer's replicas and the predicted skew (module doc)."""
    layers = [plan_layer(c, ranks, slots) if sum(c) else None for c in counts]
    live = [x for x in layers if x]
    before = sum(x["imbalance_before"] for x in live)
    after = sum(x["imbalance_after"] for x in live)
    out = {"ranks": ranks, "slots_per_rank_per_layer": slots, "layers": layers,
           "imbalance_routes_before": round(before, 1), "imbalance_routes_after": round(after, 1),
           "kept_share": round(after / before, 4) if before else None}
    if measured_skew_ms is not None and before:
        out["skew_ms_before"] = measured_skew_ms
        out["skew_ms_after_predicted"] = round(measured_skew_ms * after / before, 3)
    return out


def replica_memory_gb(slots: int, layers: int, expert_bytes: float = 17.7e6) -> float:
    """GPU memory per rank for `slots` replicas in each of `layers` layers (DeepSeek-V4.1-Flash: w13 4608 x 5120 and
    w2 5120 x 2304 at FP4, about 17.7 MB an expert, scales aside)."""
    return round(slots * layers * expert_bytes / 1e9, 2)
