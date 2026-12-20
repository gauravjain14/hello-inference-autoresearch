"""Streaming Triton kernels for speculative rejection sampling (resin.backend.cuda.verification).

Computes target/draft log-sum-exp, acceptance counts, and FP64 residual CDF sampling directly
over raw BF16/FP16/FP32 logits in four launches without materializing full-vocab FP32 softmax
tensors. Zero host synchronization; CUDA-graph safe.

No ``from __future__ import annotations``: Triton inspects constexpr annotations at JIT time.
"""

import torch
import triton
import triton.language as tl

_NUM_TILES = 32
_BLOCK = 1024


@triton.jit
def _lse_partial_kernel(
    target_logits,
    draft_logits,
    temperatures,
    rejection_rows,
    t_max_out,
    t_sum_out,
    d_max_out,
    d_sum_out,
    vocab,
    t_sb,
    t_sg,
    d_sb,
    d_sg,
    WIDTH: tl.constexpr,
    NUM_TILES: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid_rg = tl.program_id(0)
    tile = tl.program_id(1)
    row = pid_rg // WIDTH
    col = pid_rg % WIDTH
    is_rej = tl.load(rejection_rows + row) != 0
    out_idx = pid_rg.to(tl.int64) * NUM_TILES + tile
    zero_i32 = row * 0
    zero_f32 = zero_i32.to(tl.float32)
    neg_inf = zero_f32 - float("inf")
    if not is_rej:
        tl.store(t_max_out + out_idx, neg_inf)
        tl.store(t_sum_out + out_idx, zero_f32)
        tl.store(d_max_out + out_idx, neg_inf)
        tl.store(d_sum_out + out_idx, zero_f32)
        return
    raw_temp = tl.load(temperatures + row).to(tl.float32)
    min_temp = zero_f32 + 1e-6
    temp = tl.where(raw_temp > min_temp, raw_temp, min_temp)
    inv_temp = 1.0 / temp
    tile_size = (vocab + NUM_TILES - 1) // NUM_TILES
    start = tile * tile_size
    end_cand = start + tile_size
    vocab_i32 = zero_i32 + vocab
    end = tl.where(end_cand < vocab_i32, end_cand, vocab_i32)
    t_base = target_logits + row.to(tl.int64) * t_sb + col.to(tl.int64) * t_sg
    d_base = draft_logits + row.to(tl.int64) * d_sb + col.to(tl.int64) * d_sg

    t_m = neg_inf
    t_s = zero_f32
    d_m = neg_inf
    d_s = zero_f32
    lane = tl.arange(0, BLOCK)
    neg_inf_vec = tl.zeros((BLOCK,), dtype=tl.float32) - float("inf")
    zero_vec = tl.zeros((BLOCK,), dtype=tl.float32)
    pos = start
    while pos < end:
        offs = pos + lane
        valid = offs < end
        tv = tl.load(t_base + offs, mask=valid, other=0).to(tl.float32) * inv_temp
        dv = tl.load(d_base + offs, mask=valid, other=0).to(tl.float32) * inv_temp
        tv = tl.where(valid, tv, neg_inf_vec)
        dv = tl.where(valid, dv, neg_inf_vec)

        t_bm = tl.max(tv, axis=0)
        t_nm = tl.where(t_m > t_bm, t_m, t_bm)
        if t_nm > neg_inf:
            t_s = t_s * tl.exp(t_m - t_nm) + tl.sum(tl.where(valid, tl.exp(tv - t_nm), zero_vec), axis=0)
            t_m = t_nm

        d_bm = tl.max(dv, axis=0)
        d_nm = tl.where(d_m > d_bm, d_m, d_bm)
        if d_nm > neg_inf:
            d_s = d_s * tl.exp(d_m - d_nm) + tl.sum(tl.where(valid, tl.exp(dv - d_nm), zero_vec), axis=0)
            d_m = d_nm

        pos = pos + BLOCK

    tl.store(t_max_out + out_idx, t_m)
    tl.store(t_sum_out + out_idx, t_s)
    tl.store(d_max_out + out_idx, d_m)
    tl.store(d_sum_out + out_idx, d_s)


@triton.jit
def _accept_decide_kernel(
    drafts,
    targets,
    target_logits,
    draft_logits,
    temperatures,
    rejection_rows,
    u_accept,
    t_max_in,
    t_sum_in,
    d_max_in,
    d_sum_in,
    accepted_out,
    t_lse_out,
    d_lse_out,
    t_sb,
    t_sg,
    d_sb,
    d_sg,
    drafts_sb,
    targets_sb,
    u_acc_sb,
    WIDTH: tl.constexpr,
    NUM_TILES: tl.constexpr,
):
    row = tl.program_id(0)
    is_rej = tl.load(rejection_rows + row) != 0
    zero_i32 = row * 0
    zero_f32 = zero_i32.to(tl.float32)
    min_temp = zero_f32 + 1e-6
    raw_temp = tl.load(temperatures + row).to(tl.float32)
    temp = tl.where(raw_temp > min_temp, raw_temp, min_temp)
    inv_temp = 1.0 / temp
    tiles = tl.arange(0, NUM_TILES)
    acc = zero_i32.to(tl.int64)
    alive = zero_i32 + 1

    for g in tl.static_range(WIDTH):
        draft_id = tl.load(drafts + row.to(tl.int64) * drafts_sb + g).to(tl.int64)
        target_id = tl.load(targets + row.to(tl.int64) * targets_sb + g).to(tl.int64)
        rg = row.to(tl.int64) * WIDTH + g
        if is_rej:
            base = rg * NUM_TILES + tiles
            tm_vec = tl.load(t_max_in + base)
            ts_vec = tl.load(t_sum_in + base)
            tm = tl.max(tm_vec, axis=0)
            ts = tl.sum(ts_vec * tl.exp(tm_vec - tm), axis=0)
            t_lse = tm + tl.log(ts)

            dm_vec = tl.load(d_max_in + base)
            ds_vec = tl.load(d_sum_in + base)
            dm = tl.max(dm_vec, axis=0)
            ds = tl.sum(ds_vec * tl.exp(dm_vec - dm), axis=0)
            d_lse = dm + tl.log(ds)

            tl.store(t_lse_out + rg, t_lse)
            tl.store(d_lse_out + rg, d_lse)

            t_x = tl.load(target_logits + row.to(tl.int64) * t_sb + g * t_sg + draft_id).to(tl.float32) * inv_temp
            d_x = tl.load(draft_logits + row.to(tl.int64) * d_sb + g * d_sg + draft_id).to(tl.float32) * inv_temp
            p_x = tl.exp(t_x - t_lse)
            q_x = tl.exp(d_x - d_lse)
            u = tl.load(u_accept + row.to(tl.int64) * u_acc_sb + g).to(tl.float32)
            kept = (u * q_x <= p_x).to(tl.int32)
        else:
            tl.store(t_lse_out + rg, zero_f32)
            tl.store(d_lse_out + rg, zero_f32)
            kept = (draft_id == target_id).to(tl.int32)
        alive = alive & kept
        acc = acc + alive.to(tl.int64)

    tl.store(accepted_out + row, acc)


@triton.jit
def _residual_cdf_partial_kernel(
    target_logits,
    draft_logits,
    temperatures,
    rejection_rows,
    accepted,
    t_lse_in,
    d_lse_in,
    tile_sums_out,
    vocab,
    t_sb,
    t_sg,
    d_sb,
    d_sg,
    WIDTH: tl.constexpr,
    NUM_TILES: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    tile = tl.program_id(1)
    acc = tl.load(accepted + row)
    is_rej = (tl.load(rejection_rows + row) != 0) & (acc < WIDTH)
    out_idx = row.to(tl.int64) * NUM_TILES + tile
    zero_i32 = row * 0
    zero_f32 = zero_i32.to(tl.float32)
    zero_f64 = zero_i32.to(tl.float64)
    if not is_rej:
        tl.store(tile_sums_out + out_idx, zero_f64)
        return
    raw_temp = tl.load(temperatures + row).to(tl.float32)
    min_temp = zero_f32 + 1e-6
    temp = tl.where(raw_temp > min_temp, raw_temp, min_temp)
    inv_temp = 1.0 / temp
    rg = row.to(tl.int64) * WIDTH + acc
    t_lse = tl.load(t_lse_in + rg)
    d_lse = tl.load(d_lse_in + rg)
    tile_size = (vocab + NUM_TILES - 1) // NUM_TILES
    start = tile * tile_size
    end_cand = start + tile_size
    vocab_i32 = zero_i32 + vocab
    end = tl.where(end_cand < vocab_i32, end_cand, vocab_i32)
    t_base = target_logits + row.to(tl.int64) * t_sb + acc * t_sg
    d_base = draft_logits + row.to(tl.int64) * d_sb + acc * d_sg

    lane = tl.arange(0, BLOCK)
    zero_f64_vec = tl.zeros((BLOCK,), dtype=tl.float64)
    total = zero_f64
    pos = start
    while pos < end:
        offs = pos + lane
        valid = offs < end
        tv = tl.load(t_base + offs, mask=valid, other=0).to(tl.float32) * inv_temp
        dv = tl.load(d_base + offs, mask=valid, other=0).to(tl.float32) * inv_temp
        p_v = tl.exp(tv - t_lse)
        q_v = tl.exp(dv - d_lse)
        diff = p_v - q_v
        res = tl.where(valid & (diff > 0.0), diff.to(tl.float64), zero_f64_vec)
        total = total + tl.sum(res, axis=0)
        pos = pos + BLOCK

    tl.store(tile_sums_out + out_idx, total)


@triton.jit
def _residual_sample_kernel(
    targets,
    target_logits,
    draft_logits,
    temperatures,
    rejection_rows,
    u_residual,
    accepted,
    t_lse_in,
    d_lse_in,
    tile_sums_in,
    bonus_out,
    vocab,
    t_sb,
    t_sg,
    d_sb,
    d_sg,
    targets_sb,
    u_res_sb,
    WIDTH: tl.constexpr,
    NUM_TILES: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    acc = tl.load(accepted + row)
    after = tl.load(targets + row.to(tl.int64) * targets_sb + acc).to(tl.int64)
    is_rej = (tl.load(rejection_rows + row) != 0) & (acc < WIDTH)
    if not is_rej:
        tl.store(bonus_out + row, after)
        return
    tiles = tl.arange(0, NUM_TILES)
    ts = tl.load(tile_sums_in + row.to(tl.int64) * NUM_TILES + tiles)
    tile_cdf = tl.cumsum(ts, axis=0)
    total = tl.max(tile_cdf, axis=0)
    if total <= 0.0:
        tl.store(bonus_out + row, after)
        return
    zero_i32 = row * 0
    zero_f32 = zero_i32.to(tl.float32)
    zero_f64 = zero_i32.to(tl.float64)
    u = tl.load(u_residual + row.to(tl.int64) * u_res_sb + acc).to(tl.float64)
    u_pos = tl.where(u > 0.0, u, zero_f64)
    draw_raw = u_pos * total
    draw = tl.where(draw_raw < total, draw_raw, total)
    pos_tile = ts > 0.0
    zero_tiles = tl.zeros((NUM_TILES,), dtype=tl.int32)
    zero_tiles_f64 = tl.zeros((NUM_TILES,), dtype=tl.float64)
    last_pos_tile = tl.max(tl.where(pos_tile, tiles, zero_tiles), axis=0)
    win_tile = tl.min(tl.where(pos_tile & (tile_cdf >= draw), tiles, zero_tiles + last_pos_tile), axis=0)
    running = tl.sum(tl.where(tiles == win_tile - 1, tile_cdf, zero_tiles_f64), axis=0)

    raw_temp = tl.load(temperatures + row).to(tl.float32)
    min_temp = zero_f32 + 1e-6
    temp = tl.where(raw_temp > min_temp, raw_temp, min_temp)
    inv_temp = 1.0 / temp
    rg = row.to(tl.int64) * WIDTH + acc
    t_lse = tl.load(t_lse_in + rg)
    d_lse = tl.load(d_lse_in + rg)
    tile_size = (vocab + NUM_TILES - 1) // NUM_TILES
    start = win_tile * tile_size
    end_cand = start + tile_size
    vocab_i32 = zero_i32 + vocab
    end = tl.where(end_cand < vocab_i32, end_cand, vocab_i32)
    t_base = target_logits + row.to(tl.int64) * t_sb + acc * t_sg
    d_base = draft_logits + row.to(tl.int64) * d_sb + acc * d_sg

    lane = tl.arange(0, BLOCK)
    zero_f64_vec = tl.zeros((BLOCK,), dtype=tl.float64)
    neg_one_vec = tl.zeros((BLOCK,), dtype=tl.int64) - 1
    vocab_i64_vec = tl.zeros((BLOCK,), dtype=tl.int64) + vocab
    neg_one = zero_i32.to(tl.int64) - 1
    vocab_i64 = zero_i32.to(tl.int64) + vocab
    found_idx = neg_one
    last_pos_idx = neg_one
    found = zero_i32
    pos = start
    while pos < end:
        offs = pos + lane
        valid = offs < end
        tv = tl.load(t_base + offs, mask=valid, other=0).to(tl.float32) * inv_temp
        dv = tl.load(d_base + offs, mask=valid, other=0).to(tl.float32) * inv_temp
        p_v = tl.exp(tv - t_lse)
        q_v = tl.exp(dv - d_lse)
        diff = p_v - q_v
        res = tl.where(valid & (diff > 0.0), diff.to(tl.float64), zero_f64_vec)
        pos_mask = valid & (res > 0.0)
        blk_last = tl.max(tl.where(pos_mask, offs.to(tl.int64), neg_one_vec), axis=0)
        last_pos_idx = tl.where(blk_last >= 0, blk_last, last_pos_idx)
        blk_cdf = running + tl.cumsum(res, axis=0)
        hit = pos_mask & (blk_cdf >= draw)
        blk_first = tl.min(tl.where(hit, offs.to(tl.int64), vocab_i64_vec), axis=0)
        take = (found == 0) & (blk_first < vocab_i64)
        found_idx = tl.where(take, blk_first, found_idx)
        found = tl.where(take, 1, found)
        running = running + tl.sum(res, axis=0)
        pos = pos + BLOCK

    result_idx = tl.where(found != 0, found_idx, tl.where(last_pos_idx >= 0, last_pos_idx, after))
    tl.store(bonus_out + row, result_idx)


def decide_triton(
    drafts: torch.Tensor,
    draft_logits: torch.Tensor,
    targets: torch.Tensor,
    target_logits: torch.Tensor,
    temperatures: torch.Tensor,
    rejection_rows: torch.Tensor,
    u_accept: torch.Tensor,
    u_residual: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Streaming CUDA Triton implementation of ``verification.decide``."""
    rows, width = drafts.shape
    vocab = draft_logits.shape[-1]
    device = drafts.device
    if rows == 0:
        return (
            torch.empty((0,), dtype=torch.int64, device=device),
            torch.empty((0,), dtype=torch.int64, device=device),
        )
    if width == 0:
        return (
            torch.zeros((rows,), dtype=torch.int64, device=device),
            targets[:, 0].to(torch.int64).contiguous(),
        )
    if draft_logits.stride(-1) != 1:
        draft_logits = draft_logits.contiguous()
    if target_logits.stride(-1) != 1:
        target_logits = target_logits.contiguous()
    if drafts.stride(-1) != 1:
        drafts = drafts.contiguous()
    if targets.stride(-1) != 1:
        targets = targets.contiguous()
    if u_accept.stride(-1) != 1:
        u_accept = u_accept.contiguous()
    if u_residual.stride(-1) != 1:
        u_residual = u_residual.contiguous()
    temperatures = temperatures.contiguous()
    rejection_rows = rejection_rows.to(torch.uint8).contiguous()

    rg = rows * width
    t_max = torch.empty((rg, _NUM_TILES), dtype=torch.float32, device=device)
    t_sum = torch.empty((rg, _NUM_TILES), dtype=torch.float32, device=device)
    d_max = torch.empty((rg, _NUM_TILES), dtype=torch.float32, device=device)
    d_sum = torch.empty((rg, _NUM_TILES), dtype=torch.float32, device=device)
    _lse_partial_kernel[(rg, _NUM_TILES)](
        target_logits,
        draft_logits,
        temperatures,
        rejection_rows,
        t_max,
        t_sum,
        d_max,
        d_sum,
        vocab,
        target_logits.stride(0),
        target_logits.stride(1),
        draft_logits.stride(0),
        draft_logits.stride(1),
        WIDTH=width,
        NUM_TILES=_NUM_TILES,
        BLOCK=_BLOCK,
        num_warps=8,
    )

    accepted = torch.empty((rows,), dtype=torch.int64, device=device)
    t_lse = torch.empty((rows, width), dtype=torch.float32, device=device)
    d_lse = torch.empty((rows, width), dtype=torch.float32, device=device)
    _accept_decide_kernel[(rows,)](
        drafts,
        targets,
        target_logits,
        draft_logits,
        temperatures,
        rejection_rows,
        u_accept,
        t_max,
        t_sum,
        d_max,
        d_sum,
        accepted,
        t_lse,
        d_lse,
        target_logits.stride(0),
        target_logits.stride(1),
        draft_logits.stride(0),
        draft_logits.stride(1),
        drafts.stride(0),
        targets.stride(0),
        u_accept.stride(0),
        WIDTH=width,
        NUM_TILES=_NUM_TILES,
        num_warps=2,
    )

    tile_sums = torch.empty((rows, _NUM_TILES), dtype=torch.float64, device=device)
    _residual_cdf_partial_kernel[(rows, _NUM_TILES)](
        target_logits,
        draft_logits,
        temperatures,
        rejection_rows,
        accepted,
        t_lse,
        d_lse,
        tile_sums,
        vocab,
        target_logits.stride(0),
        target_logits.stride(1),
        draft_logits.stride(0),
        draft_logits.stride(1),
        WIDTH=width,
        NUM_TILES=_NUM_TILES,
        BLOCK=_BLOCK,
        num_warps=8,
    )

    bonus = torch.empty((rows,), dtype=torch.int64, device=device)
    _residual_sample_kernel[(rows,)](
        targets,
        target_logits,
        draft_logits,
        temperatures,
        rejection_rows,
        u_residual,
        accepted,
        t_lse,
        d_lse,
        tile_sums,
        bonus,
        vocab,
        target_logits.stride(0),
        target_logits.stride(1),
        draft_logits.stride(0),
        draft_logits.stride(1),
        targets.stride(0),
        u_residual.stride(0),
        WIDTH=width,
        NUM_TILES=_NUM_TILES,
        BLOCK=_BLOCK,
        num_warps=8,
    )
    return accepted, bonus


__all__ = ["decide_triton"]
