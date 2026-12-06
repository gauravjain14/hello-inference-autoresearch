"""Neon M6: popularity-balanced static expert placement for the replicated-row EP MoE (RESIN_M_MOE_PLACEMENT).

The skew. Under EP4 with replicated decode rows (RESIN_STACK_CP_MOE_REDUCE=1, experts.replicated_experts) every rank
runs its own experts on every row and one all-reduce adds the partials, so the all-reduce finishes only when the rank
with the most work arrives. At decode row counts the Humming W4A8 expert GEMMs are weight-bandwidth bound: a rank's
time follows how many DISTINCT local experts the step activates (about 17.7 MB of FP4 weights read per active expert),
not its route count. KB dsv41/h200x4/decode/allreduce-skew-is-expert-imbalance: 94-98% of the waiting is these GEMMs,
skew / expert time = 0.35, the slowest rank changing from layer to layer.

The cause is the contiguous shard (expert e on rank e * ranks // experts, TensorParallelLayout.even_shard). Routing is
highly skewed per layer and the hot experts cluster by id, so one rank's 96 experts carry most of a layer's
activations. From the measured route counts (neon-tp4-v1 profile, decode b1..b16 at 100k context, every layer):

  expected distinct active experts per rank, max / mean     contiguous      balanced (this module, one key)
    decode b1  (21.1 distinct experts per layer visit)         1.40               1.07
    decode b16 (99.5 distinct experts per layer visit)         1.26               1.02
    worst layer at b1                                          3.39               1.27

With the per-step routing noise added back (Monte Carlo, each expert active with its calibrated probability) the
max-rank active experts drop 1.47x -> 1.35x of the mean at b1 and 1.20x -> 1.11x at b16: 0.63 and 2.27 fewer expert
weight reads on the critical path per MoE layer (x 43 layers, about 5.4 us each). The noise part no static placement
removes.

The lever. Per layer, assign experts to ranks by greedy LPT on each expert's expected activation probability
q_e = 1 - (1 - p_e) ** key_routes (p_e its share of the layer's routes, key_routes = 144, the b4 visit size: the key
that balances b1 and b16 best in the simulation), heaviest first, each to the least-loaded rank that still has room
(experts / ranks slots each; ties by expert id then rank). Pure Python on integer counts: every rank computes the same
placement. Each rank loads exactly its experts (MoEWeights), and the routed kernels find them through vLLM's
global -> local expert_map (VllmHummingExperts), which they read already: no added kernel, no added memory, and every
route's arithmetic is unchanged; only which rank's BF16 partial a route's contribution lands in moves.

RESIN_M_MOE_PLACEMENT=1 enables it (lane_m flag `moe_placement`); RESIN_M_MOE_PLACEMENT_FILE overrides the bundled
counts (expert_placement_dsv41_h200x4.json, same schema: {"experts", "layers", "key_routes", "counts"[layer][expert]};
refresh it from production traffic with infra/launcher/route_counts.py). Layers without counts (DSpark MTP stages) and
geometries the file does not describe keep the contiguous shard.
"""

from __future__ import annotations

import json
import os
from collections.abc import Sequence
from functools import cache
from pathlib import Path

DEFAULT_FILE = Path(__file__).with_name("expert_placement_dsv41_h200x4.json")
DEFAULT_KEY_ROUTES = 144


def placement_file() -> Path:
    raw = os.environ.get("RESIN_M_MOE_PLACEMENT_FILE", "").strip()
    return Path(raw) if raw else DEFAULT_FILE


@cache
def load(path: str) -> dict:
    with open(path, encoding="utf-8") as fh:
        data = json.load(fh)
    counts = data["counts"]
    experts = int(data["experts"])
    if not counts or any(len(row) != experts for row in counts):
        raise ValueError(f"{path}: counts must be [layers][{experts}]")
    if any(int(c) < 0 for row in counts for c in row):
        raise ValueError(f"{path}: route counts must be nonnegative")
    return data


def activation_key(counts: Sequence[int], key_routes: int = DEFAULT_KEY_ROUTES) -> list[float]:
    """Each expert's probability of being active in a visit of key_routes independent routes."""
    total = sum(int(c) for c in counts)
    if total <= 0:
        return [0.0] * len(counts)
    return [1.0 - (1.0 - int(c) / total) ** key_routes for c in counts]


def balanced(counts: Sequence[int], ranks: int, *, key_routes: int = DEFAULT_KEY_ROUTES) -> list[tuple[int, ...]]:
    """Owned global expert ids per rank (ascending), experts / ranks each: LPT on activation_key (module doc)."""
    experts = len(counts)
    if ranks <= 0 or experts % ranks:
        raise ValueError(f"{experts} experts cannot be split evenly over {ranks} ranks")
    slots = experts // ranks
    key = activation_key(counts, key_routes)
    load = [0.0] * ranks
    owned: list[list[int]] = [[] for _ in range(ranks)]
    for e in sorted(range(experts), key=lambda x: (-key[x], x)):
        r = min((r for r in range(ranks) if len(owned[r]) < slots), key=lambda r: (load[r], r))
        load[r] += key[e]
        owned[r].append(e)
    return [tuple(sorted(o)) for o in owned]


def contiguous(experts: int, ranks: int) -> list[tuple[int, ...]]:
    """TensorParallelLayout.even_shard over every rank (the default placement)."""
    width = experts // ranks
    return [tuple(range(r * width, (r + 1) * width)) for r in range(ranks)]


@cache
def _layer_placement(path: str, layer: int, ranks: int) -> tuple[tuple[int, ...], ...] | None:
    data = load(path)
    counts = data["counts"]
    if not 0 <= layer < len(counts) or sum(int(c) for c in counts[layer]) <= 0:
        return None
    return tuple(balanced(counts[layer], ranks, key_routes=int(data.get("key_routes", DEFAULT_KEY_ROUTES))))


def owned_experts(layer: int, *, experts: int, ranks: int, rank: int) -> tuple[int, ...] | None:
    """This rank's experts in `layer` under RESIN_M_MOE_PLACEMENT, or None for the contiguous shard (flag off, one
    rank, a layer without counts, or a file for another expert count)."""
    from resin_models_cuda.deepseek_v41.lane_m import flag

    if not flag("moe_placement") or ranks <= 1 or experts % ranks:
        return None
    path = str(placement_file())
    if int(load(path)["experts"]) != experts:
        return None
    placed = _layer_placement(path, int(layer), int(ranks))
    return None if placed is None else placed[rank]
