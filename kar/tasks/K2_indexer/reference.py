"""K2: DeepSeek-V4.1 FP4 indexer, scoring fused with its top-k selections, on the native 68 B index-K pages.

logit[r, t] = sum_h w[r, h] * relu(qi[r, h] . k[t])        (32 heads, head_dim 128, one shared key per token)

* qi = the model's index query: q [rows, 32, 128] BF16 (the index Q-B output) -> RoPE on dims 64..127 at positions[r]
  (cos_sin[pos] = cos x32 | sin x32; non-NeoX pairs; re = fmaf(x0, cos, -(x1*sin)), im = fmaf(x0, sin, x1*cos) in
  fp32, as the checkpoint's complex multiply and the Blackwell fused transform compute it) -> BF16 -> FP4 fake quant
  (e2m1, UE8M0 scale per 32 = 2^ceil(log2(amax/6)), ties to even). k = exact dequantization of the FP4 index row.
  These roundings are the model's, so `reference` and `exact` share qi (k2fmt.index_query).
* Visible keys of row r: dense layers (candidates.shape[1] == 0) every key t < lengths[r]; CED consumers
  (candidates [rows, 2048]) the keys 8 * candidates[r, j] + o (o < 8) with candidate >= 0 and key < lengths[r].
  Row r's key t: page block_table[r, t // T], slot t % T, T = index_cache.shape[1].
* Outputs (no logits buffer): the top-512 logits of each row over its visible keys, sorted descending (fp32), padded
  with SENTINEL = finfo(float32).min where fewer than 512 keys are visible. The CED source layer (`source`) also returns
  the top-2048 block scores, sorted descending, concatenated after them (one fp32 [rows, 512 + 2048] tensor): a block is 8 consecutive keys, its score the max visible logit in it,
  and each row's last visible block scores BIG = finfo(float32).max (the engine's +inf: it is always a candidate).
  The indices behind these values are the engine kernel's real output; they are not compared here (ties).
* Precision: per-head scores, relu, the head-weighted sum and the selections in fp32 (`reference`); fp64 (`exact`).
"""
import torch
import torch.nn.functional as F

from k2fmt import CAND_BLOCK, DIM, HEADS, SENTINEL, dequant_keys, index_query

TOPK, TOPK_BLOCKS = 512, 2048
BIG = torch.finfo(torch.float32).max
SCORE_BYTES = 1 << 28          # per-chunk budget for the score (and gathered key) tensors


def _topk_sorted(x, k):
    if x.shape[1] < k:
        x = F.pad(x, (0, k - x.shape[1]), value=SENTINEL)
    return x.topk(k, dim=1, largest=True, sorted=True).values


def select(logits, lens, source):
    """logits [b, n] with masked entries = SENTINEL (dense: column = key) -> [top-512] or [top-512, top-2048 blocks]."""
    top = _topk_sorted(logits, TOPK)
    if not source:
        return [top]
    blocks = F.pad(logits, (0, -logits.shape[1] % CAND_BLOCK), value=SENTINEL).unflatten(1, (-1, CAND_BLOCK)).amax(-1)
    last = (lens[:, None] + CAND_BLOCK - 1) // CAND_BLOCK - 1                 # -1 for an empty row: nothing forced
    blocks = torch.where(torch.arange(blocks.shape[1], device=blocks.device)[None] == last,
                         torch.full_like(blocks, BIG), blocks)
    return [top, _topk_sorted(blocks, TOPK_BLOCKS)]


def logits_chunks(qi, weights, index_cache, block_table, lengths, next_n, candidates, work):
    """Yield (a, b, logits [b - a, n]) row chunks; no host syncs (kar graph-captures the baseline)."""
    rows, dev = qi.shape[0], qi.device
    tokens = index_cache.shape[1]
    q, w = qi.to(work), weights.to(work)
    lens = lengths.long()
    item = torch.finfo(work).bits // 8
    if not candidates.shape[1]:                                        # dense: each request's keys, once
        cap = block_table.shape[1] * tokens                            # every length is <= this
        t = torch.arange(cap, device=dev)
        step = max(1, SCORE_BYTES // (HEADS * cap * item))
        for lo in range(0, rows, next_n):
            hi = min(rows, lo + next_n)
            page = block_table[lo, t // tokens]
            seen = t < lens[lo:hi].max()                               # keys any row of the request sees
            keys = dequant_keys(index_cache, torch.where(seen, page, 0), t % tokens, work)
            keys = keys.masked_fill(~seen[:, None], 0)
            for a in range(lo, hi, step):
                b = min(hi, a + step)
                s = torch.einsum("rhd,td->rht", q[a:b], keys).relu_()
                logit = (s * w[a:b, :, None]).sum(1)
                yield a, b, logit.masked_fill(t[None] >= lens[a:b, None], SENTINEL)
        return
    ncol = candidates.shape[1] * CAND_BLOCK                            # CED: each row's candidate positions
    step = max(1, SCORE_BYTES // ((HEADS + DIM) * ncol * item))
    for a in range(0, rows, step):
        b = min(rows, a + step)
        cand = candidates[a:b].long()
        t = (cand[..., None] * CAND_BLOCK + torch.arange(CAND_BLOCK, device=dev)).flatten(1)
        valid = (cand >= 0).repeat_interleave(CAND_BLOCK, 1) & (t < lens[a:b, None])
        tc = torch.where(valid, t, 0)
        pages = block_table[a:b].gather(1, tc // tokens).flatten()
        keys = dequant_keys(index_cache, torch.where(valid.flatten(), pages, 0), (tc % tokens).flatten(),
                            work).view(b - a, ncol, -1).masked_fill(~valid[..., None], 0)
        s = torch.einsum("rhd,rtd->rht", q[a:b], keys).relu_()
        logit = (s * w[a:b, :, None]).sum(1)
        yield a, b, logit.masked_fill(~valid, SENTINEL)


def _index(q, positions, cos_sin, weights, index_cache, block_table, lengths, next_n, source, candidates, work):
    qi = index_query(q, positions, cos_sin)
    rows = q.shape[0]
    source = bool(source) and not candidates.shape[1]
    outs = [torch.empty(rows, TOPK, dtype=work, device=q.device)]
    if source:
        outs.append(torch.empty(rows, TOPK_BLOCKS, dtype=work, device=q.device))
    for a, b, logit in logits_chunks(qi, weights, index_cache, block_table, lengths, next_n, candidates, work):
        for o, v in zip(outs, select(logit, lengths[a:b].long(), source)):
            o[a:b] = v
    return outs[0] if len(outs) == 1 else torch.cat(outs, 1)    # source: [rows, 512 + 2048], one tensor


def reference(q, positions, cos_sin, weights, index_cache, block_table, lengths, next_n, source, candidates):
    return _index(q, positions, cos_sin, weights, index_cache, block_table, lengths, next_n, source, candidates,
                  torch.float32)


def exact(q, positions, cos_sin, weights, index_cache, block_table, lengths, next_n, source, candidates):
    return _index(q, positions, cos_sin, weights, index_cache, block_table, lengths, next_n, source, candidates,
                  torch.float64)
