"""Lane M: the DSpark Markov loop as one fused step per draft position (sm90, Triton).

Stage-1 per position: embedding lookup + a 129,280 x 256 BF16 head GEMM (FP32 out) + a full-vocabulary FP32 add +
a single-CTA argmax (~27 us). Fused: split over vocabulary tiles, each program gathers the previous token's
embedding row, computes its tile of the Markov bias in FP32 (FMA, fixed order), adds the draft logits and keeps
the tile's (max, first index); a second kernel reduces the tiles with torch.argmax's tie rule (lowest index).
Draft tokens only: target logprobs are unaffected (verification is lossless).
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from resin_models_cuda.deepseek_v41.lane_m import _launch, gdc_launch_dependents, gdc_wait


@triton.jit
def _markov_tiles(
    logits_ptr, logits_stride, emb_ptr, head_ptr, prev_ptr, pmax_ptr, pidx_ptr, V, NT, B,
    R: tl.constexpr, BLOCK_V: tl.constexpr,
):
    """One vocabulary tile for every row: the [BLOCK_V, R] head tile is read from HBM once."""
    tile = tl.program_id(0)
    v = tile * BLOCK_V + tl.arange(0, BLOCK_V)
    vm = v < V
    k = tl.arange(0, R)
    w = tl.load(head_ptr + v.to(tl.int64)[:, None] * R + k[None, :], mask=vm[:, None], other=0.0).to(tl.float32)
    gdc_wait()
    for row in range(B):
        prev = tl.load(prev_ptr + row).to(tl.int64)
        e = tl.load(emb_ptr + prev * R + k).to(tl.float32)
        bias = tl.sum(w * e[None, :], axis=1)
        x = tl.load(logits_ptr + row.to(tl.int64) * logits_stride + v, mask=vm, other=float("-inf")) + bias
        x = tl.where(vm, x, float("-inf"))
        best = tl.max(x, axis=0)
        idx = tl.min(tl.where(x == best, v, 2147483647), axis=0)
        tl.store(pmax_ptr + row * NT + tile, best)
        tl.store(pidx_ptr + row * NT + tile, idx)
    gdc_launch_dependents()


@triton.jit
def _markov_reduce(pmax_ptr, pidx_ptr, out_ptr, NT, NT_P2: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    t = tl.arange(0, NT_P2)
    tm = t < NT
    gdc_wait()
    m = tl.load(pmax_ptr + row * NT + t, mask=tm, other=float("-inf"))
    i = tl.load(pidx_ptr + row * NT + t, mask=tm, other=2147483647)
    best = tl.max(m, axis=0)
    tl.store(out_ptr + row, tl.min(tl.where(m == best, i, 2147483647), axis=0).to(tl.int64))


@triton.jit
def _markov_reduce_pair(pmax_ptr, pidx_ptr, pair_ptr, vocab_offset, NT, NT_P2: tl.constexpr):
    """Reduce tile (max, idx) to a single [B, 2] int32 pair: (bitcast_i32(best_fp32), global_idx)."""
    row = tl.program_id(0).to(tl.int64)
    t = tl.arange(0, NT_P2)
    tm = t < NT
    gdc_wait()
    m = tl.load(pmax_ptr + row * NT + t, mask=tm, other=float("-inf"))
    i = tl.load(pidx_ptr + row * NT + t, mask=tm, other=2147483647)
    best = tl.max(m, axis=0)
    idx = tl.min(tl.where(m == best, i, 2147483647), axis=0) + vocab_offset
    tl.store(pair_ptr + row * 2 + 0, best.to(tl.int32, bitcast=True))
    tl.store(pair_ptr + row * 2 + 1, idx)
    gdc_launch_dependents()


@triton.jit
def _markov_tp_pick(gathered_ptr, out_ptr, B, TP: tl.constexpr, TP_P2: tl.constexpr):
    """Select global argmax across TP gathered [TP, B, 2] int32 pairs with lowest-index tie-breaking."""
    row = tl.program_id(0).to(tl.int64)
    r = tl.arange(0, TP_P2)
    rm = r < TP
    base = (r.to(tl.int64) * B + row) * 2
    gdc_wait()
    bits = tl.load(gathered_ptr + base + 0, mask=rm, other=0)
    vals = tl.where(rm, bits.to(tl.float32, bitcast=True), float("-inf"))
    idxs = tl.load(gathered_ptr + base + 1, mask=rm, other=2147483647)
    best = tl.max(vals, axis=0)
    win = tl.min(tl.where(vals == best, idxs, 2147483647), axis=0)
    tl.store(out_ptr + row, win.to(tl.int64))
    gdc_launch_dependents()


MARKOV_BLOCK_V = 128


def markov_step(logits, embed_weight, head_weight, previous):
    """logits [B, V] FP32 (any row stride), embed/head weights [V, R] BF16, previous [B] int -> next ids [B] int64
    = argmax(logits + head(embed(previous)))."""
    rows, vocab = logits.shape
    rank = head_weight.shape[1]
    assert logits.stride(-1) == 1 and head_weight.is_contiguous() and embed_weight.is_contiguous()
    tiles = triton.cdiv(vocab, MARKOV_BLOCK_V)
    pmax = torch.empty((rows, tiles), dtype=torch.float32, device=logits.device)
    pidx = torch.empty((rows, tiles), dtype=torch.int32, device=logits.device)
    out = torch.empty((rows,), dtype=torch.int64, device=logits.device)
    if rows:
        _launch(_markov_tiles, (tiles,), logits, logits.stride(0), embed_weight, head_weight,
                previous.contiguous(), pmax, pidx, vocab, tiles, rows, R=rank, BLOCK_V=MARKOV_BLOCK_V, num_warps=4)
        _launch(_markov_reduce, (rows,), pmax, pidx, out, tiles, NT_P2=triton.next_power_of_2(tiles), num_warps=8)
    return out


def markov_step_tp(local_logits, full_embed_weight, local_head_weight, previous, vocab_offset, tp):
    """TP-sharded fused Markov step: runs local argmax on [B, V_local] and gathers only [B, 2] int32 per rank."""
    import torch.distributed as dist

    rows, local_vocab = local_logits.shape
    rank = local_head_weight.shape[1]
    assert local_logits.stride(-1) == 1 and local_head_weight.is_contiguous() and full_embed_weight.is_contiguous()
    out = torch.empty((rows,), dtype=torch.int64, device=local_logits.device)
    if not rows:
        return out
    tiles = triton.cdiv(local_vocab, MARKOV_BLOCK_V)
    pmax = torch.empty((rows, tiles), dtype=torch.float32, device=local_logits.device)
    pidx = torch.empty((rows, tiles), dtype=torch.int32, device=local_logits.device)
    pair = torch.empty((rows, 2), dtype=torch.int32, device=local_logits.device)
    _launch(_markov_tiles, (tiles,), local_logits, local_logits.stride(0), full_embed_weight, local_head_weight,
            previous.contiguous(), pmax, pidx, local_vocab, tiles, rows, R=rank, BLOCK_V=MARKOV_BLOCK_V, num_warps=4)
    _launch(_markov_reduce_pair, (rows,), pmax, pidx, pair, int(vocab_offset), tiles,
            NT_P2=triton.next_power_of_2(tiles), num_warps=8)
    gathered = torch.empty((tp.size, rows, 2), dtype=torch.int32, device=local_logits.device)
    dist.all_gather_into_tensor(gathered, pair, group=tp.process_group)
    _launch(_markov_tp_pick, (rows,), gathered, out, rows, TP=tp.size, TP_P2=max(2, triton.next_power_of_2(tp.size)),
            num_warps=1)
    return out
