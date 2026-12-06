"""Neon M6 Tier-1 Mid-State Oracle (1x H200): the replicated-row MoE all-reduce's critical path under a
popularity-balanced expert placement (RESIN_M_MOE_PLACEMENT=1, deepseek_v41/expert_placement.py).

CUPTI (neon-tp4-v11): the flashinfer two-shot all-reduce takes 27-29 us/call against 5.0 us (6 rows) / 9.12 us (96
rows) in an isolated CUDA graph. Under EP4 with replicated decode rows every rank runs its own experts on every row and
the MoE all-reduce completes only when the rank with the most active experts arrives (KB dsv41/h200x4/decode/
allreduce-skew-is-expert-imbalance: 94-98% of the waiting is the Humming expert GEMMs, sigma 0.35). The measured route
counts show why: with the contiguous shard (expert e on rank e // 96) the hot experts of a layer cluster on one rank
(expected active-expert max/mean 1.40 at b1, worst layer 3.39). Every all-reduce backend is a dead end here (the
symm_* rows of the dead-end list); the expert-TP split (attempt 1, m6_moe_etp4_vs_ep4) was slower (0.855x) and
failed accuracy. This oracle moves no arithmetic: it changes which rank owns which whole expert.

What reaches the all-reduce is max over ranks of each rank's routed-expert time. On one GPU the oracle builds the four
ranks' real Humming W4A8 expert modules (vllm_moe.VllmHummingExperts, DeepSeek-V4.1-Flash shapes: 384 experts, hidden
5120, intermediate 2304, top-6, v11's RESIN_M_MOE_ORDERED=1 + RESIN_M_FUSED_ALIGN=1, deterministic) twice:

  baseline  (as deployed): rank r owns experts [96r, 96r + 96)  (start=96r, contiguous expert_map)
  candidate (RESIN_M_MOE_PLACEMENT=1): rank r owns expert_placement.owned_experts(layer, rank=r), loaded into its 96
            slots in that order, found through the expert_map built from local_ids (the engine's MoEWeights +
            RoutedExperts path)

and replays each rank's CUDA graph (inside torch.inference_mode) on routing drawn from the measured per-layer route
shares (bundled expert_placement_dsv41_h200x4.json, neon-tp4-v1 profile): every row draws its 6 experts without
replacement from the layer's popularity. baseline_us / candidate_us = mean over draws of max_r t_r.

Correctness: the four baseline partials and the four candidate partials must sum to the same MoE output. Every route's
arithmetic is identical (same expert weights, same per-row FP8 casts); only which rank's BF16 partial a route lands in
moves, so the difference is BF16 partial rounding (FP32 partials are also compared, in the notes).
"""
from __future__ import annotations

import json
import math
import os

import pytest
import torch

DIM, INTER, EXPERTS, TOPK, RANKS = 5120, 2304, 384, 6, 4
LOCAL = EXPERTS // RANKS
ROWS_PER_SEQ = 6  # 1 + draft_tokens (5) verify rows per sequence


def _emit_oracle(payload: dict) -> None:
    line = json.dumps(payload)
    print(f"[FORGE_ORACLE] {line}", flush=True)
    rep = os.environ.get("ARC_OPTEST_REPORT")
    if rep:
        with open(rep, "a", encoding="utf-8") as fh:
            fh.write(line + "\n")


def _placement_module():
    from resin_models_cuda.deepseek_v41 import expert_placement

    return expert_placement


def _expected_active_imbalance(ep, counts, owned) -> float:
    q = ep.activation_key(counts)
    loads = [sum(q[e] for e in o) for o in owned]
    return max(loads) / max(sum(loads) / len(loads), 1e-12)


def test_m6_placement_is_a_balanced_partition():
    """Tier 0 (CPU): every layer's placement is a deterministic partition into 4 x 96 experts and lowers the expected
    active-expert imbalance against the contiguous shard."""
    ep = _placement_module()
    data = ep.load(str(ep.DEFAULT_FILE))
    assert data["experts"] == EXPERTS and len(data["counts"]) == data["layers"] == 43
    contiguous = ep.contiguous(EXPERTS, RANKS)
    assert contiguous[1] == tuple(range(96, 192))
    before = after = 0.0
    for layer, counts in enumerate(data["counts"]):
        placed = ep._layer_placement(str(ep.DEFAULT_FILE), layer, RANKS)
        assert placed is not None
        assert placed == tuple(ep.balanced(counts, RANKS))  # deterministic, the same on every rank
        assert sorted(e for o in placed for e in o) == list(range(EXPERTS))
        assert all(len(o) == LOCAL and list(o) == sorted(o) for o in placed)
        b = _expected_active_imbalance(ep, counts, contiguous)
        a = _expected_active_imbalance(ep, counts, placed)
        assert a <= b + 1e-9, (layer, a, b)
        before, after = before + b, after + a
    before, after = before / len(data["counts"]), after / len(data["counts"])
    assert after < 1.05 < 1.15 < before, (before, after)
    # Uniform popularity has nothing to balance: LPT deals the experts round-robin by id.
    flat = ep.balanced([7] * EXPERTS, RANKS)
    assert [len(o) for o in flat] == [LOCAL] * RANKS and flat[0][:3] == (0, 4, 8)
    with pytest.raises(ValueError):
        ep.balanced([1] * 10, RANKS)


def _gumbel(shape, gen, device):
    u = torch.rand(shape, generator=gen, device=device).clamp_(1e-12, 1.0 - 1e-7)
    return -torch.log(-torch.log(u))


def _routing(logp: torch.Tensor, rows: int, gen: torch.Generator):
    """Every row draws TOPK distinct experts from the layer's measured route shares (Gumbel top-k)."""
    scores = logp[None, :] + _gumbel((rows, EXPERTS), gen, logp.device)
    ids = scores.topk(TOPK, -1).indices
    weights = torch.softmax(torch.randn(rows, TOPK, generator=gen, device=logp.device), -1) * 1.5
    return ids.to(torch.int32), weights.float()


class _Graphed:
    """One module's forward captured once on static inputs (decode-style), replayed per routing draw."""

    def __init__(self, module, hidden, ids, weights, out_dtype):
        self.module = module
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(3):
                module(hidden, ids, weights, out_dtype=out_dtype)
        torch.cuda.current_stream().wait_stream(s)
        torch.cuda.synchronize()
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.out = module(hidden, ids, weights, out_dtype=out_dtype)
        torch.cuda.synchronize()

    def time_us(self, iters: int) -> float:
        for _ in range(3):
            self.graph.replay()
        ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        ev0.record()
        for _ in range(iters):
            self.graph.replay()
        ev1.record()
        torch.cuda.synchronize()
        return ev0.elapsed_time(ev1) * 1000.0 / iters


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0), reason="needs an sm90 GPU"
)
def test_m6_expert_placement_critical_path_graph(monkeypatch):
    pytest.importorskip("humming.forward")
    # neon-tp4-v11's MoE settings; the candidate adds RESIN_M_MOE_PLACEMENT=1 (read through lane_m.flag).
    monkeypatch.setenv("RESIN_M_MOE_ORDERED", os.environ.get("RESIN_M_MOE_ORDERED", "1"))
    monkeypatch.setenv("RESIN_M_FUSED_ALIGN", os.environ.get("RESIN_M_FUSED_ALIGN", "1"))
    monkeypatch.setenv("RESIN_M_MOE_PLACEMENT", "1")
    from resin_models_cuda.deepseek_v41.lane_m import flag

    flag.cache_clear()
    try:
        _oracle()
    finally:
        flag.cache_clear()


def _pick_layers(ep, data) -> list[int]:
    raw = os.environ.get("ARC_M6_LAYERS", "").strip()
    if raw:
        return [int(v) for v in raw.split(",") if v.strip()]
    contiguous = ep.contiguous(EXPERTS, RANKS)
    ranked = sorted(range(len(data["counts"])),
                    key=lambda li: -_expected_active_imbalance(ep, data["counts"][li], contiguous))
    # the worst layer and the quartiles of the contiguous imbalance: what the sum over 43 layers is made of
    n = len(ranked)
    return [ranked[0], ranked[n // 4], ranked[n // 2], ranked[(3 * n) // 4]]


def _oracle():
    from resin_models_cuda.deepseek_v41.vllm_moe import VllmHummingExperts

    ep = _placement_module()
    data = ep.load(str(ep.DEFAULT_FILE))
    dev = torch.device("cuda")
    u8 = torch.uint8
    g = torch.Generator(device=dev).manual_seed(11)
    w13 = torch.randint(0, 256, (EXPERTS, 2 * INTER, DIM // 2), generator=g, device=dev, dtype=u8)
    s13 = torch.randint(118, 123, (EXPERTS, 2 * INTER, DIM // 32), generator=g, device=dev, dtype=u8)
    w2 = torch.randint(0, 256, (EXPERTS, DIM, INTER // 2), generator=g, device=dev, dtype=u8)
    s2 = torch.randint(118, 123, (EXPERTS, DIM, INTER // 32), generator=g, device=dev, dtype=u8)
    base_mods = [
        VllmHummingExperts(*(t[r * LOCAL:(r + 1) * LOCAL].clone() for t in (w13, s13, w2, s2)), start=r * LOCAL,
                           num_experts=EXPERTS, swiglu_limit=10.0, deterministic=True)
        for r in range(RANKS)
    ]
    row_counts = [int(v) for v in os.environ.get("ARC_M6_ROWS", "6,96").split(",") if v.strip()]
    draws = int(os.environ.get("ARC_M6_DRAWS", "10"))
    iters = int(os.environ.get("ARC_M6_ITERS", "20"))
    layers = _pick_layers(ep, data)
    for layer in layers:
        owned = [ep.owned_experts(layer, experts=EXPERTS, ranks=RANKS, rank=r) for r in range(RANKS)]
        assert all(o is not None for o in owned), "RESIN_M_MOE_PLACEMENT=1 must place every main layer"
        assert sorted(e for o in owned for e in o) == list(range(EXPERTS))
        rank_of = {e: r for r, o in enumerate(owned) for e in o}
        cand_mods = []
        for r, o in enumerate(owned):
            idx = torch.tensor(o, dtype=torch.long, device=dev)
            mod = VllmHummingExperts(*(t.index_select(0, idx) for t in (w13, s13, w2, s2)), start=0,
                                     num_experts=EXPERTS, swiglu_limit=10.0, deterministic=True, local_ids=o)
            expect = torch.full((EXPERTS,), -1, dtype=torch.int32, device=dev)
            expect[idx] = torch.arange(LOCAL, dtype=torch.int32, device=dev)
            assert torch.equal(mod.expert_map, expect)
            cand_mods.append(mod)
        counts = torch.tensor(data["counts"][layer], dtype=torch.float64, device=dev)
        logp = torch.log(counts / counts.sum() + 1e-12).float()
        imb_before = _expected_active_imbalance(ep, data["counts"][layer], ep.contiguous(EXPERTS, RANKS))
        imb_after = _expected_active_imbalance(ep, data["counts"][layer], owned)
        with torch.inference_mode():
            for rows in row_counts:
                hg = torch.Generator(device=dev).manual_seed(1000 + rows + 7 * layer)
                hidden = (torch.randn(rows, DIM, generator=hg, device=dev) * 0.5).bfloat16()
                ids0, w0 = _routing(logp, rows, hg)
                ids, weights = ids0.clone(), w0.clone()
                base_g = [_Graphed(m, hidden, ids, weights, torch.bfloat16) for m in base_mods]
                cand_g = [_Graphed(m, hidden, ids, weights, torch.bfloat16) for m in cand_mods]
                rg = torch.Generator(device=dev).manual_seed(77 + rows + 1000 * layer)
                crit_b, crit_c, mean_b, rank0_b, distinct, act_b, act_c = [], [], [], [], [], [], []
                acc = None
                for k in range(draws):
                    di, dw = _routing(logp, rows, rg)
                    ids.copy_(di)
                    weights.copy_(dw)
                    t_b = [x.time_us(iters) for x in base_g]
                    t_c = [x.time_us(iters) for x in cand_g]
                    crit_b.append(max(t_b))
                    crit_c.append(max(t_c))
                    mean_b.append(sum(t_b) / RANKS)
                    rank0_b.append(t_b[0])
                    active = di.unique().tolist()
                    distinct.append(len(active))
                    act_b.append(max(sum(1 for e in active if e // LOCAL == r) for r in range(RANKS)))
                    act_c.append(max(sum(1 for e in active if rank_of[e] == r) for r in range(RANKS)))
                    if k == 0:
                        for x in (*base_g, *cand_g):
                            x.graph.replay()
                        torch.cuda.synchronize()
                        base_sum = sum(x.out.float() for x in base_g)
                        cand_parts = [x.out.clone() for x in cand_g]
                        cand_sum = sum(p.float() for p in cand_parts)
                        for x in cand_g:  # replay determinism of the candidate
                            x.graph.replay()
                        torch.cuda.synchronize()
                        replay_eq = all(torch.equal(p, x.out) for p, x in zip(cand_parts, cand_g))
                        eager = [m(hidden, ids, weights, out_dtype=torch.bfloat16) for m in cand_mods]
                        torch.cuda.synchronize()
                        graph_eq = all(torch.equal(p, e) for p, e in zip(cand_parts, eager))
                        # FP32 partials: the routes' arithmetic itself (no BF16 partial rounding)
                        b32 = sum(m(hidden, ids, weights, out_dtype=torch.float32) for m in base_mods)
                        c32 = sum(m(hidden, ids, weights, out_dtype=torch.float32) for m in cand_mods)
                        torch.cuda.synchronize()
                        rel32 = float((c32 - b32).norm().item() / max(b32.norm().item(), 1e-6))
                        diff = (cand_sum - base_sum).abs()
                        acc = {
                            "max_abs": float(diff.max().item()),
                            "rel_l2": float(diff.norm().item() / max(base_sum.norm().item(), 1e-6)),
                            "scale": max(base_sum.abs().max().item(), 1e-6),
                            "rel32": rel32,
                            "replay_eq": bool(replay_eq),
                            "graph_eq": bool(graph_eq),
                        }
                base_us = sum(crit_b) / draws
                cand_us = sum(crit_c) / draws
                sigma = (sum(crit_b) - sum(rank0_b)) / max(sum(rank0_b), 1e-6)
                visit = "b1" if rows <= ROWS_PER_SEQ else "b16"
                measured_distinct = data["distinct_experts_per_visit"][visit][layer] if rows in (6, 96) else None
                _emit_oracle({
                    "name": f"m6_moe_placement_L{layer}_r{rows}",
                    "op_family": "moe_ep_skew",
                    "baseline_us": round(base_us, 2),
                    "candidate_us": round(cand_us, 2),
                    "bytes_moved": 0,
                    "max_abs_diff": round(acc["max_abs"], 6),
                    "rel_l2_diff": round(acc["rel_l2"], 6),
                    "bit_exact": bool(acc["max_abs"] == 0.0),
                    "graph_eq": acc["graph_eq"],
                    "replay_self_eq": acc["replay_eq"],
                    # BF16 partials: each of the 4 per-rank roundings is <= 2^-9 of its partial; 2^-5 of the output's
                    # largest magnitude leaves 4x margin over the worst case of four of them.
                    "tol_abs": round(acc["scale"] / 32.0, 6),
                    "tol_rel": 0.01,
                    "ranks_checked": RANKS,
                    "notes": (
                        f"CUDA-graph us, inference_mode; MoE critical path max_r(rank expert time), layer {layer}, "
                        f"{draws} routing draws from its measured route shares (distinct experts/visit "
                        f"{sum(distinct) / draws:.1f}, measured {measured_distinct}); contiguous rank0 "
                        f"{sum(rank0_b) / draws:.1f} mean {sum(mean_b) / draws:.1f} max {base_us:.1f} "
                        f"(sigma (max-rank0)/rank0 {sigma:.3f}, measured B-1 0.35); placed max {cand_us:.1f}; "
                        f"max-rank active experts {sum(act_b) / draws:.2f} -> {sum(act_c) / draws:.2f}; expected "
                        f"active max/mean {imb_before:.3f} -> {imb_after:.3f}; FP32-partials rel_l2 {acc['rel32']:.2e}"
                    ),
                })
                del base_g, cand_g
                torch.cuda.synchronize()
        del cand_mods
        torch.cuda.empty_cache()
