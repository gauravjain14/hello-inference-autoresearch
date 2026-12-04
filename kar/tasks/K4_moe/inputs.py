"""K4 inputs: the rows one EP4 rank receives (routing.py), their global top-6 ids and routing weights, and the
rank's 96 experts in the checkpoint's packed layout (w13 [96, 4608, 2560] u8, s13 [96, 4608, 160] u8 UE8M0,
w2 [96, 5120, 1152] u8, s2 [96, 5120, 72] u8).

edge: None | "clamp" (larger weight scales: |h| exceeds the SwiGLU limit 10 often)
      | "foreign" (a quarter of the rows carry no local expert: graph padding / stale rows; their output is 0).
DSpark draft MoE layers: experts=128, local_n=32, topk=3 (same expert shapes).
Expert TP (ETP4): start=0, local_n=384 (every expert on every GPU), inter=576 = this GPU's slice of the 2304
intermediate columns (Resin's current 128-aligned split is 640/640/512/512); all node tokens arrive.
"""
import torch

from routing import LOCAL, TOPK, routes

DIM, INTER = 5120, 2304


def make(seed, tokens, start=96, edge=None, experts=384, local_n=LOCAL, topk=TOPK, inter=INTER, device="cuda"):
    g = torch.Generator(device=device).manual_seed(seed)
    idx, _ = routes(tokens, start, 0, experts, local_n, topk)
    idx = idx.to(device)
    rows = idx.shape[0]
    if edge == "foreign":
        n = max(1, rows // 4)
        other = (start + local_n + torch.arange(topk, device=device)[None] * 7
                 + torch.arange(n, device=device)[:, None]) % experts
        other = torch.where((other >= start) & (other < start + local_n), (other + local_n) % experts, other)
        idx = idx.clone()
        idx[:n] = other.int()
    x = torch.randn(rows, DIM, generator=g, device=device).bfloat16()
    raw = torch.rand(rows, topk, generator=g, device=device) + 0.05
    w = (raw / raw.sum(-1, keepdim=True) * 1.5).float()
    lo, hi = (121, 126) if edge == "clamp" else (118, 123)        # clamp: large W13 scales push |h| past 10 often
    w13 = torch.randint(0, 256, (local_n, 2 * inter, DIM // 2), generator=g, device=device, dtype=torch.uint8)
    s13 = torch.randint(lo, hi, (local_n, 2 * inter, DIM // 32), generator=g, device=device, dtype=torch.uint8)
    w2 = torch.randint(0, 256, (local_n, DIM, inter // 2), generator=g, device=device, dtype=torch.uint8)
    lo2, hi2 = (115, 120) if edge == "clamp" else (118, 123)      # ... while W2 keeps outputs O(1-10)
    s2 = torch.randint(lo2, hi2, (local_n, DIM, inter // 32), generator=g, device=device, dtype=torch.uint8)
    return x, idx, w, w13, s13, w2, s2, start
