"""Inputs for K2 with the engine's real geometry.

`batch` requests x `next_n` consecutive query rows each (DSpark verify: next_n = K+1 = 6; prefill: one request,
next_n = 2048). Request b's context is ctx - (b * 7919) % (ctx // 4 + 1) (ragged, ctx is the longest); its rows sit
at positions context - next_n .. context - 1, and see (position + 1) // ratio index keys (the engine's klen). Index
keys live in a strided page view: 128 // ratio tokens per page, pages scattered at random in a pool 1.25x the size
needed; rows of one request share one block-table row (replicated per row, as the engine's metadata is), -1 past the
request's pages. Pool pages use the engine's slab geometry (page stride 202752 B, offset of layer 8 / layer 20's index
section) when the pool fits in 512 MB, else a packed stride (page + 1536 B, offset 768) to keep inputs small.
Every byte the kernel may not use (unused pages, slots past a request's last key, gaps between pages) is 0xFF: a UE8M0
byte of 255 is 2^128 (inf in fp32), so a kernel that lets an invisible key reach a visible logit fails.

mode "dense": the top-512 over every visible key (C2 layers 2, 8, 14); "source": the same plus the top-2048 blocks of 8
keys (C1 layer 20, the CED source); "ced": a consumer's top-512 over candidate blocks [rows, 2048] (block size 8,
sorted ascending, -1 tail, as DeepSelect returns them): a verify request draws 2047 blocks + each row's last
visible block (always selected: candidate_block_max scores it +inf), each later row swapping 256 of the 2047 for new
ones; a prefill chunk's rows pick 2047 of a shared hot set of 3072 blocks; contexts under 2048 blocks select all.

edge: None | "padded" (request 0's rows have length 0, table -1, candidates -1: CUDA-graph padding rows)
      | "messy" (ced: candidates shuffled, some -1, some past the row's length) | "huge" (q heads x 2^40 and x 2^-40 with
      their weights x 2^-40 / 2^40, blocks within a head 2^10 apart) | "ties" (q values on FP4 rounding ties,
      amax = 6 * 2^k and 3 * 2^k, zero blocks, a zero head) | "rope" (q heads whose FP4 rounding differs if RoPE is computed with another fp32 rounding).
"""
import torch

from k2fmt import CAND_BLOCK, CAND_TOPK, DIM, HEADS, ROW, e2m1_rne, fma32, quant_index_rows, yarn_cos_sin

ENGINE_STRIDE = 202752                    # CacheGeometry.parent_bytes // packing for the 43-layer V4.1 config
ENGINE_OFFSET = {1: 105216, 2: 96512}     # index sections of layer 20 (C1) and layer 8 (C2) inside a parent page
REPLACE, HOT = 256, 3072


def structure(batch, next_n, ctx, ratio=1, mode="dense", edge=None):
    """Deterministic structure shared by make() and opmodel.py."""
    tokens = 128 // ratio
    reqs = []
    for b in range(batch):
        context = ctx - (b * 7919) % (ctx // 4 + 1)
        pos = [max(0, context - next_n + j) for j in range(next_n)]
        lens = [(p + 1) // ratio for p in pos]
        if edge == "padded" and b == 0:
            lens = [0] * next_n
        lmax = max(lens)
        r = dict(pos=pos, lens=lens, lmax=lmax, pages=-(-lmax // tokens))
        if mode == "ced" and lmax:
            nb = [-(-n // CAND_BLOCK) for n in lens]
            live = [n for n in nb if n]
            pool = min(live) - 1                               # blocks every row sees in full, none a last block
            if max(nb) <= CAND_TOPK:
                r.update(regime="all", k=0, h=0, r=0)
            elif next_n > 64:
                h = min(pool, HOT)
                r.update(regime="hot", h=h, k=min(CAND_TOPK - 1, h), r=0)
            else:
                k = min(CAND_TOPK - 1, pool)
                r.update(regime="verify", k=k, h=0, r=min(REPLACE, (pool - k) // max(1, next_n - 1)))
        reqs.append(r)
    return dict(tokens=tokens, reqs=reqs, rows=batch * next_n)


def counts(batch, next_n, ctx, ratio=1, mode="dense", edge=None):
    """Visible (row, key) pairs and distinct key tokens read (per request, keys are shared by its rows). Exact for
    every shape but edge="messy", whose removed and out-of-range candidates it ignores (an upper bound)."""
    st = structure(batch, next_n, ctx, ratio, mode, edge)
    pairs = unique = table = 0
    for r in st["reqs"]:
        lens = r["lens"]
        if not r["lmax"]:
            continue
        table += r["pages"]
        if mode != "ced" or r["regime"] == "all":
            pairs += sum(lens)
            unique += r["lmax"]
            continue
        last = {}
        for n in lens:                                       # each row's own last block, partly visible
            if n:
                lb = (n - 1) // CAND_BLOCK
                last[lb] = max(last.get(lb, 0), n - CAND_BLOCK * lb)
        pairs += sum(CAND_BLOCK * r["k"] + n - CAND_BLOCK * ((n - 1) // CAND_BLOCK) for n in lens if n)
        shared = r["h"] if r["regime"] == "hot" else r["k"] + (len(lens) - 1) * r["r"]
        unique += CAND_BLOCK * shared + sum(last.values())
    return dict(rows=st["rows"], pairs=pairs, unique=unique, table=table)


def _keys(g, n, device):
    k = torch.randn(n, DIM, generator=g, device=device)
    return k * torch.exp(0.3 * torch.randn(n, 1, generator=g, device=device))


def _rope_edge(qv, positions, cos_sin, g):
    """Give heads of every row a RoPE pair whose BF16 result sits on the fp32 rounding boundary that decides an FP4
    tie: the checkpoint's fused multiply-add and the unfused (or other fused) form then quantize differently. The pair's
    32-block also holds a pair of norm 5.5, which fixes the block scale at 1."""
    dev = qv.device
    mids = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5], device=dev)
    ulp = torch.tensor([2.0 ** -10, 2.0 ** -9, 2.0 ** -8, 2.0 ** -8, 2.0 ** -7], device=dev)
    bounds = torch.cat((mids + ulp / 2, mids - ulp / 2, -mids - ulp / 2, -mids + ulp / 2))
    x1 = ((torch.rand(1024, generator=g, device=dev) * 3 - 1.5).bfloat16().float())
    for r in range(qv.shape[0]):
        table = cos_sin[positions[r].long()]
        c, s = table[:32, None, None], table[32:, None, None]                  # [32 pairs, 1, 1]
        x0 = ((bounds[None, None, :] + x1[None, :, None] * s) / c)              # [32, 1024, 20]
        x0 = x0.bfloat16()
        bits = x0.view(torch.int16)
        cand = torch.stack((bits - 1, bits, bits + 1), -1).view(torch.bfloat16).float()     # neighbouring BF16s
        X1 = x1[None, :, None, None].expand_as(cand)
        C, S = c[..., None].expand_as(cand), s[..., None].expand_as(cand)
        spec = fma32(cand, C, -(X1 * S)).bfloat16().float()
        unf = (cand * C - X1 * S).bfloat16().float()
        alt = fma32(-X1, S, cand * C).bfloat16().float()
        f = [e2m1_rne(v.clamp(-6, 6)) for v in (spec, unf, alt)]
        ok = ((f[0] != f[1]) | (f[0] != f[2])) & (cand.pow(2) + X1.pow(2) < 12.0) & (c.abs()[..., None] > 0.2)
        hits = ok.nonzero()
        if not len(hits):
            continue
        hits = hits[torch.randperm(len(hits), generator=g, device=dev)[:HEADS]]
        for h, (j, i, b, n) in enumerate(hits.tolist()):
            base = 64 + (32 if j >= 16 else 0)                                   # the 32-block holding pair j
            qv[r, h, base:base + 32] = (torch.rand(32, generator=g, device=dev) - 0.5) * 0.6
            big = (j % 16 + 8) % 16
            qv[r, h, base + 2 * big] = 5.5
            qv[r, h, base + 2 * big + 1] = 0.0
            qv[r, h, 64 + 2 * j] = cand[j, i, b, n]
            qv[r, h, 64 + 2 * j + 1] = x1[i]


def _ties_edge(qv, g):
    """Non-rotated dims 0..63: block 0 has amax exactly 6 * 2^e and the rest on e2m1 rounding ties; block 1 is all zero
    (heads 0 mod 4), or has amax exactly 3 * 2^e (heads 1 mod 4: scale 2^(e-1)) with ties; one head is all zero."""
    rows, dev = qv.shape[0], qv.device
    ties = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, 0.0], device=dev)
    e = torch.exp2(torch.randint(-3, 4, (rows, HEADS, 1), generator=g, device=dev).float())
    sign = torch.where(torch.rand(rows, HEADS, 64, generator=g, device=dev) < 0.5, -1.0, 1.0)
    pick = ties[torch.randint(0, len(ties), (rows, HEADS, 64), generator=g, device=dev)]
    qv[..., :32] = pick[..., :32] * e * sign[..., :32]
    qv[..., 0] = 6 * e[..., 0] * sign[..., 0]
    qv[:, 1::4, 32:64] = pick[:, 1::4, 32:] * (e[:, 1::4] / 2) * sign[:, 1::4, 32:]
    qv[:, 1::4, 33] = 3 * e[:, 1::4, 0]
    qv[:, 0::4, 32:64] = 0.0
    qv[:, HEADS - 1] = 0.0


def make(seed, batch, next_n, ctx, ratio=1, mode="dense", edge=None, device="cuda"):
    g = torch.Generator(device=device).manual_seed(seed)
    cpu = torch.Generator().manual_seed(seed)
    st = structure(batch, next_n, ctx, ratio, mode, edge)
    tokens, rows, reqs = st["tokens"], st["rows"], st["reqs"]

    # ---- index-K pool
    need = sum(r["pages"] for r in reqs)
    pool = need + need // 4 + 1
    if pool * ENGINE_STRIDE <= 1 << 29:
        stride, offset = ENGINE_STRIDE, ENGINE_OFFSET[ratio]
    else:
        stride, offset = tokens * ROW + 1536, 768
    storage = torch.full((pool * stride + offset,), 255, dtype=torch.uint8, device=device)
    cache = storage.as_strided((pool, tokens, 1, ROW), (stride, ROW, ROW, 1), offset)
    flat = cache.reshape(pool, tokens * ROW)
    place = torch.randperm(pool, generator=cpu).to(device)
    table = torch.full((rows, max(r["pages"] for r in reqs) + 1), -1, dtype=torch.int32, device=device)
    used = 0
    for b, r in enumerate(reqs):
        if not r["lmax"]:
            continue
        pages = place[used: used + r["pages"]]
        used += r["pages"]
        table[b * next_n:(b + 1) * next_n, :r["pages"]] = pages.int()
        for lo in range(0, r["lmax"], 1 << 20):
            t = torch.arange(lo, min(r["lmax"], lo + (1 << 20)), device=device)
            codes, exps = quant_index_rows(_keys(g, len(t), device))
            p, s = pages[t // tokens][:, None], (t % tokens)[:, None]
            flat[p, s * 64 + torch.arange(64, device=device)] = codes
            flat[p, tokens * 64 + s * 4 + torch.arange(4, device=device)] = exps

    positions = torch.tensor([p for r in reqs for p in r["pos"]], dtype=torch.int32, device=device)
    lengths = torch.tensor([n for r in reqs for n in r["lens"]], dtype=torch.int32, device=device)

    # ---- CED candidate blocks
    if mode == "ced":
        cand = torch.full((rows, CAND_TOPK), -1, dtype=torch.int32, device=device)
        for b, r in enumerate(reqs):
            if not r["lmax"]:
                continue
            nb = [-(-n // CAND_BLOCK) for n in r["lens"]]
            pool_blocks = min(n for n in nb if n) - 1
            if r["regime"] == "all":
                sets = [torch.arange(n, device=device) for n in nb]
            elif r["regime"] == "hot":                     # all rows at once
                hot = torch.randperm(pool_blocks, generator=cpu)[: r["h"]].to(device)
                pick = torch.rand(next_n, r["h"], generator=g, device=device).argsort(-1)[:, : r["k"]]
                last = torch.tensor(nb, device=device)[:, None] - 1
                sel = torch.cat((hot[pick], last), 1).sort(-1).values
                cand[b * next_n:(b + 1) * next_n, : r["k"] + 1] = torch.where(last >= 0, sel, -1).int()
                continue
            else:
                k, rep = r["k"], r["r"]
                own = torch.randperm(pool_blocks, generator=cpu)[: k + (next_n - 1) * rep].to(device)
                current, sets = own[:k].clone(), []
                for j, n in enumerate(nb):
                    if j and rep:
                        drop = torch.randperm(k, generator=cpu)[:rep].to(device)
                        current[drop] = own[k + (j - 1) * rep: k + j * rep]
                    sets.append(torch.cat((current, torch.tensor([n - 1], device=device))))
            for j, (sel, n) in enumerate(zip(sets, r["lens"])):
                if n:
                    cand[b * next_n + j, : len(sel)] = sel.sort().values.int()
        if edge == "messy":
            slot = torch.arange(CAND_TOPK, device=device)
            order = torch.rand(rows, CAND_TOPK, generator=g, device=device).argsort(-1)
            cand = cand.gather(1, order)
            past = (lengths.long()[:, None] + CAND_BLOCK - 1) // CAND_BLOCK + slot % 5
            cand = torch.where((slot % 31 == 5) & (lengths[:, None] > 0), past.int(), cand)
            cand = torch.where(slot % 9 == 4, -1, cand).int()
    else:
        cand = torch.empty(rows, 0, dtype=torch.int32, device=device)

    # ---- query, weights, RoPE table
    cos_sin = yarn_cos_sin(ctx + 8).to(device)
    chan = torch.exp(0.5 * torch.randn(HEADS, DIM, generator=g, device=device))
    qv = torch.randn(rows, HEADS, DIM, generator=g, device=device) * chan
    if edge == "huge":                                   # q scales up to 2^45 and down to 2^-45 (FP16 overflows)
        qv[:, 0::2] *= 2.0 ** 40
        qv[:, 1::4] *= 2.0 ** -40
        qv[..., :32] *= 2.0 ** 5
        qv[..., 96:] *= 2.0 ** -5
    elif edge == "ties":
        _ties_edge(qv, g)
    elif edge == "rope":
        _rope_edge(qv, positions, cos_sin, g)
    q = qv.to(torch.bfloat16)
    # weights_proj output (BF16) * index_head_dim^-0.5 * n_heads^-0.5 (= 2^-6, exact), as the engine computes it
    weights = torch.randn(rows, HEADS, generator=g, device=device).to(torch.bfloat16) * (DIM ** -0.5 * HEADS ** -0.5)
    if edge == "huge":                                   # keep logits O(1): w x 2^-40 / 2^40 on the scaled heads
        weights[:, 0::2] *= 2.0 ** -40
        weights[:, 1::4] *= 2.0 ** 40
    return q, positions, cos_sin, weights, cache, table, lengths, next_n, mode == "source", cand
