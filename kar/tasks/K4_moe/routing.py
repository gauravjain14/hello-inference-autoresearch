"""Routing structure for K4 inputs (CPU, deterministic per shape): which rows arrive at one EP4 rank and which of
their 6 experts it owns. Shared by inputs.py and opmodel.py.

Every token of the node (4 attention-DP ranks) picks 6 distinct experts of 384 (mildly skewed popularity, like a
trained router with load-balancing bias). FlashInfer's EP all-to-all sends a token to each rank that owns at least one
of its experts, so this rank (experts [start, start + 96)) receives exactly the tokens with a local expert; their
other ids stay global and must be ignored.
"""
import torch

EXPERTS, LOCAL, TOPK = 384, 96, 6


def routes(tokens, start=96, struct_seed=0, experts=EXPERTS, local_n=LOCAL, topk=TOPK):
    """DSpark draft MoE layers: experts=128, local_n=32, topk=3."""
    g = torch.Generator().manual_seed(1234 + 7919 * tokens + struct_seed + experts)
    popularity = torch.exp(torch.randn(experts, generator=g) * 0.5)          # mild skew
    noise = -torch.log(-torch.log(torch.rand(tokens, experts, generator=g).clamp(1e-9, 1 - 1e-9)))
    idx = (torch.log(popularity)[None] + noise).topk(topk, -1).indices    # Gumbel top-k: distinct per token
    local = (idx >= start) & (idx < start + local_n)
    keep = local.any(-1)
    return idx[keep].int(), local[keep]


def stats(tokens, start=96, experts=EXPERTS, local_n=LOCAL, topk=TOPK):
    idx, local = routes(tokens, start, 0, experts, local_n, topk)
    active = torch.unique(idx[local]).numel()
    return {"rows": idx.shape[0], "routes": int(local.sum()), "active": active}
