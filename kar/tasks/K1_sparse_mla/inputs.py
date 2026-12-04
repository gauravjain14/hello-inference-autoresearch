"""Inputs for K1 with the engine's real geometry.

Rows are `batch` requests x `q` query rows each (DSpark verify: q = K+1 = 4; prefill: one request, q = 2048), at
context `ctx`. Window rows (FP8, 128 tokens per page) and extra rows (FP4 compressed: 128 // ratio tokens per page;
FP8 draft: 8 per request) live in strided page views with a page stride larger than the page (other layers' rows sit
in between, as in Resin's slab pool), at a nonzero offset. Compressed selections overlap the way consecutive query
rows of one request do: a base set of 512, each later row replacing 64 of them (decode), or 512 picks from a shared hot
set of 4,096 rows (prefill chunk).

edge: None | "empty" (one request's rows have no visible key at all, like CUDA-graph padding rows)
      | "peaky" (q x 8: near one-hot softmax) | "sink" (sink +25: the sink dominates).
"""
import torch

from v41fmt import FP4_ROW, FP8_ROW, quant_fp4_rows, quant_fp8_rows, yarn_cos_sin

WINDOW = 128


def hot_rows(hist):
    """Distinct compressed rows a 2,048-row prefill chunk selects from: a quarter of the history, 4,096-32,768."""
    return min(hist, max(4096, min(32768, hist // 4)))


def counts(batch, q, ext, ctx, ratio=1, width=512, edge=None):
    """Deterministic structure of the inputs (shared with opmodel.py): unique rows read and valid keys."""
    rows = batch * q
    p0 = ctx - q
    win_valid = sum(min(WINDOW, p0 + j + 1) for j in range(q)) * batch
    win_unique = (p0 + q - max(0, p0 - WINDOW + 1)) * batch
    if ext == "fp4":
        hist = max(0, p0 // ratio)
        if q > 64:
            per_row, unique = min(width, hot_rows(hist)), hot_rows(hist)
        else:
            per_row = min(width, hist)
            unique = min(hist, per_row + (q - 1) * 64) if hist > width + (q - 1) * 64 else per_row
        ext_valid, ext_unique = per_row * rows, unique * batch
    elif ext == "fp8":
        ext_valid, ext_unique = min(width, 6) * rows, min(width, 6) * batch
    else:
        ext_valid = ext_unique = 0
    if edge == "empty":                                     # request 0 sees nothing
        win_valid -= sum(min(WINDOW, p0 + j + 1) for j in range(q))
        ext_valid -= ext_valid // batch
    return dict(rows=rows, win_valid=win_valid, win_unique=win_unique, ext_valid=ext_valid, ext_unique=ext_unique)


def _strided(pages, tokens, row, page_stride, offset, device):
    storage = torch.zeros(pages * page_stride + offset, dtype=torch.uint8, device=device)
    return storage.as_strided((pages, tokens, 1, row), (page_stride, row, row, 1), offset)


def make(seed, batch, q, ext, ctx, ratio=1, width=512, edge=None, device="cuda"):
    g = torch.Generator(device=device).manual_seed(seed)
    cpu = torch.Generator().manual_seed(seed)
    rows = batch * q
    p0 = ctx - q
    positions = (p0 + torch.arange(q, device=device)).repeat(batch).int()

    # ---- window cache: per request the pages covering [p0 - 127, p0 + q), placed at random in a pool twice as big
    first, last = max(0, p0 - WINDOW + 1) // 128, (p0 + q - 1) // 128
    per_req = last - first + 1
    pool = 2 * batch * per_req + 1
    place = torch.randperm(pool, generator=cpu)[: batch * per_req].view(batch, per_req).to(device)
    win_cache = _strided(pool, 128, FP8_ROW, 128 * FP8_ROW * 3, 128 * FP8_ROW, device)
    values = torch.randn(pool * 128, 512, generator=g, device=device)
    win_cache.copy_(quant_fp8_rows(values).view(pool, 128, 1, FP8_ROW))
    cols = torch.arange(WINDOW, device=device)
    wpos = positions[:, None].long() - (WINDOW - 1) + cols                     # oldest -> newest
    req = torch.arange(batch, device=device).repeat_interleave(q)[:, None]
    page = place[req, (wpos.clamp_min(0) // 128 - first).clamp(0, per_req - 1)]
    win_idx = torch.where(wpos >= 0, page * 128 + wpos % 128, -1).int()

    # ---- extra cache
    if ext == "fp4":
        tokens = 128 // ratio
        hist = max(0, p0 // ratio)
        need = (hot_rows(hist) if q > 64 else min(hist, width + (q - 1) * 64)) * batch
        pool_rows = max(tokens, 2 * need)
        pages = (pool_rows + tokens - 1) // tokens
        offset = {1: 3 * 64 * FP4_ROW, 2: 64 * FP4_ROW}[ratio]
        ext_cache = _strided(pages, tokens, FP4_ROW, 202752, offset, device)
        ext_cache.copy_(quant_fp4_rows(torch.randn(pages * tokens, 512, generator=g, device=device)).view(
            pages, tokens, 1, FP4_ROW))
        perm = torch.randperm(pages * tokens, generator=cpu).to(device)
        ext_idx = torch.full((rows, width), -1, dtype=torch.int32, device=device)
        used = 0
        for r in range(batch):
            if q > 64:                                                       # prefill: picks from a hot set
                n_hot = hot_rows(hist)
                hot = perm[used: used + n_hot]
                used += n_hot
                k = min(width, n_hot)
                pick = torch.rand(q, n_hot, generator=g, device=device).argsort(-1)[:, :k]
                sel = hot[pick].sort(-1).values
                ext_idx[r * q:(r + 1) * q, :k] = sel.int()
            else:
                k = min(width, hist)
                extra = (q - 1) * 64 if hist > width + (q - 1) * 64 else 0
                own = perm[used: used + k + extra]
                used += k + extra
                current = own[:k].clone()
                for j in range(q):
                    if j and extra:
                        drop = torch.randperm(k, generator=cpu)[:64].to(device)
                        current[drop] = own[k + (j - 1) * 64: k + j * 64]
                    ext_idx[r * q + j, :k] = current.sort().values.int()
    elif ext == "fp8":
        tokens = 8
        ext_cache = _strided(batch, tokens, FP8_ROW, tokens * FP8_ROW, 0, device)
        ext_cache.copy_(quant_fp8_rows(torch.randn(batch * tokens, 512, generator=g, device=device)).view(
            batch, tokens, 1, FP8_ROW))
        ext_idx = torch.full((rows, width), -1, dtype=torch.int32, device=device)
        k = min(width, 6)
        ext_idx[:, :k] = (req * tokens + torch.arange(k, device=device)).int()
    else:
        ext_cache = _strided(1, 64, FP4_ROW, 64 * FP4_ROW, 0, device)
        ext_idx = torch.empty(rows, 0, dtype=torch.int32, device=device)

    q_scale = 8.0 if edge == "peaky" else 1.0
    qv = (torch.randn(rows, 64, 512, generator=g, device=device) * q_scale).to(torch.bfloat16)
    sink = torch.randn(64, generator=g, device=device) * 2 + (25.0 if edge == "sink" else 0.0)
    if edge == "empty":                                                    # request 0: graph padding rows
        win_idx[:q] = -1
        ext_idx[:q] = -1
    cos_sin = yarn_cos_sin(ctx + 8).to(device)
    return qv, positions, cos_sin, win_cache, win_idx, ext_cache, ext_idx, sink, 512 ** -0.5
