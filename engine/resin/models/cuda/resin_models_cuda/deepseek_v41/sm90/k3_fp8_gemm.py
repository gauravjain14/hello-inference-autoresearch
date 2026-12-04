"""K3: DeepSeek-V4.1 block-32 FP8 projections on Hopper, in Triton.

    out[m, g, :] = act_quant(x[m, g, :]) @ W[g]^T

W[g] is the checkpoint's e4m3 weight [N, K] with one UE8M0 scale per 32 x 32 block; act_quant is the checkpoint's
per-row, per-32-K cast (UE8M0 scale 2^ceil(log2(max(amax, 1e-4) / 448)), e4m3 round to nearest even); BF16 output,
rounded once from FP32. G = 1 for the dense projections, G = 8 for the grouped O-A.

Swap-AB: weight rows are the M side of every dot (BLOCK_N of them per CTA) and the activation rows the N side, so a
decode step's 1-64 rows fill an MMA instead of padding it to 64. The K loop advances 32 values (one scale block) per
step: one FP8 dot, then the FP32 accumulator takes the dot's result times the product of its two power-of-two scales
(per-32 promotion; Hopper's FP8 MMA accumulates internally with reduced precision). The activation cast runs inside
every step from the BF16 rows, which are small and stay in L2; a prequantized input (e4m3 values with fp32 or UE8M0
scales) skips it.

Weight-bound shapes split K across CTAs. Each split writes FP32 partials to a workspace; the CTA that completes a tile
last (a per-tile arrival counter) adds the partials in split order, writes BF16 and re-arms the counter. The result
does not depend on which CTA finishes last, needs one launch, and replays under CUDA graphs. The counters belong to
one Fp8Block32Gemm (one projection), so two different projections may run concurrently on different streams; one
projection must not run on two streams at once.

PDL: griddepcontrol.wait before the first read of x, launch_dependents after the main loop (no-ops unless the launch
carries the programmatic-stream-serialization attribute).

Above SWAP_AB_MAX_ROWS rows the activations are cast once into BF16 copies of their block-32 values, the weights are
widened to a BF16 copy with their scales folded in (both exact), and DeepGEMM's bf16_gemm_nt runs per group: cuBLASLt
(FP32 compute, split-K reductions in FP32) unless DeepGEMM's deterministic algorithms are on, then DeepGEMM's sm90
BF16 kernel (FP32 accumulation).
"""

import functools
from typing import NamedTuple

import torch
import triton
import triton.language as tl

try:  # Triton >= 3.4: programmatic dependent launch primitives
    from triton.language.extra.cuda import gdc_launch_dependents as _gdc_launch, gdc_wait as _gdc_wait
except Exception:  # noqa: BLE001

    @triton.jit
    def _gdc_wait():
        pass

    @triton.jit
    def _gdc_launch():
        pass


# UE8M0 scale storage: raw bytes, or float8_e8m0fnu where torch has it.
_UE8M0_DTYPES = tuple(d for d in (torch.uint8, getattr(torch, "float8_e8m0fnu", None)) if d is not None)


@triton.jit
def _pow2_from_biased(e):
    """2^(e - 127) for an int32 biased exponent e in 1..254."""
    return (e << 23).to(tl.float32, bitcast=True)


@triton.jit
def _prefetch_l2(ptrs):
    """prefetch.global.L2 on every pointer (one 128-byte line each); the result is unused."""
    tl.inline_asm_elementwise("prefetch.global.L2 [$1];", "=r,l", [ptrs], dtype=tl.int32, is_pure=False, pack=1)


@triton.jit
def _quant_rows(xt):
    """The checkpoint's act_quant on one 32-wide block per row: xt fp32 [R, 32] -> (e4m3 [R, 32], fp32 scale [R])."""
    amax = tl.maximum(tl.max(tl.abs(xt), axis=1), 1e-4)
    # TileLang's fast_round_scale: 2^ceil(log2(amax * fp32(1/448))) from the exponent and mantissa bits.
    bits = (amax * (1.0 / 448.0)).to(tl.int32, bitcast=True)
    e = ((bits >> 23) & 0xFF) + ((bits & 0x7FFFFF) != 0).to(tl.int32)
    inv = _pow2_from_biased(254 - e)  # 1 / scale, exact
    q = tl.clamp(xt * inv[:, None], -448.0, 448.0).to(tl.float8e4nv)
    return q, _pow2_from_biased(e)


@triton.jit
def _accumulate(acc, w_rows, ws_rows, x_rows, xs_rows, n_mask, m_mask, k_lo, k_hi,
                KSUB: tl.constexpr, PREQUANT: tl.constexpr, XS_UE8M0: tl.constexpr):
    """acc [BLOCK_N, BLOCK_M] += W[rows, k_lo:k_hi] . act_quant(x[:, k_lo:k_hi])^T, one FP8 dot per 32 K promoted with
    its weight and activation scales. KSUB scale blocks per iteration keep more weight bytes in flight."""
    kb = tl.arange(0, 32)
    for kk in range(k_lo, k_hi, 32 * KSUB):
        for j in tl.static_range(KSUB):
            k = kk + 32 * j
            w_tile = tl.load(w_rows + (k + kb)[None, :], mask=n_mask[:, None], other=0.0)
            sw = _pow2_from_biased(tl.load(ws_rows + k // 32, mask=n_mask, other=127).to(tl.int32))
            if PREQUANT:
                q = tl.load(x_rows + (k + kb)[None, :], mask=m_mask[:, None], other=0.0)
                if XS_UE8M0:
                    sx = _pow2_from_biased(tl.load(xs_rows + k // 32, mask=m_mask, other=127).to(tl.int32))
                else:
                    sx = tl.load(xs_rows + k // 32, mask=m_mask, other=1.0)
            else:
                xt = tl.load(x_rows + (k + kb)[None, :], mask=m_mask[:, None], other=0.0).to(tl.float32)
                q, sx = _quant_rows(xt)
            part = tl.dot(w_tile, tl.trans(q))
            acc += part * sw[:, None] * sx[None, :]
    return acc


@triton.jit
def _accumulate_bf16(acc, w_rows, ws_rows, x_rows, xs_rows, n_mask, m_mask, k_lo, k_hi,
                     BLOCK_N: tl.constexpr, BLOCK_M: tl.constexpr, BK: tl.constexpr,
                     PREQUANT: tl.constexpr, XS_UE8M0: tl.constexpr):
    """Same sum as _accumulate with BF16 MMA on exactly dequantized operands: each [BLOCK_N, BK] weight tile is widened
    with its 32 x 32 block scales folded in, each [BLOCK_M, BK] activation tile is cast per 32 values and widened back
    (e4m3 x 2^e is exact in BF16), and the MMA accumulates in FP32 across K, so one dot covers BK values."""
    kk = tl.arange(0, BK)
    blocks = tl.arange(0, BK // 32)
    for k in range(k_lo, k_hi, BK):
        w = tl.load(w_rows + (k + kk)[None, :], mask=n_mask[:, None], other=0.0)
        sw = _pow2_from_biased(tl.load(ws_rows[:, None] + (k // 32 + blocks)[None, :], mask=n_mask[:, None],
                                       other=127).to(tl.int32))
        wb = tl.reshape(tl.reshape(w.to(tl.float32), (BLOCK_N, BK // 32, 32)) * sw[:, :, None],
                        (BLOCK_N, BK)).to(tl.bfloat16)
        if PREQUANT:
            q = tl.reshape(tl.load(x_rows + (k + kk)[None, :], mask=m_mask[:, None], other=0.0).to(tl.float32),
                           (BLOCK_M, BK // 32, 32))
            if XS_UE8M0:
                sx = _pow2_from_biased(tl.load(xs_rows[:, None] + (k // 32 + blocks)[None, :], mask=m_mask[:, None],
                                               other=127).to(tl.int32))
            else:
                sx = tl.load(xs_rows[:, None] + (k // 32 + blocks)[None, :], mask=m_mask[:, None], other=1.0)
        else:
            x3 = tl.reshape(tl.load(x_rows + (k + kk)[None, :], mask=m_mask[:, None], other=0.0).to(tl.float32),
                            (BLOCK_M, BK // 32, 32))
            amax = tl.maximum(tl.max(tl.abs(x3), axis=2), 1e-4)
            bits = (amax * (1.0 / 448.0)).to(tl.int32, bitcast=True)
            e = ((bits >> 23) & 0xFF) + ((bits & 0x7FFFFF) != 0).to(tl.int32)
            q = tl.clamp(x3 * _pow2_from_biased(254 - e)[:, :, None], -448.0, 448.0).to(tl.float8e4nv).to(tl.float32)
            sx = _pow2_from_biased(e)
        xb = tl.reshape(q * sx[:, :, None], (BLOCK_M, BK)).to(tl.bfloat16)
        acc = tl.dot(wb, tl.trans(xb), acc)
    return acc


@triton.jit
def _accumulate_fma(acc, w_rows, ws_rows, x_base, xs_base, stride_xm, stride_xsm, rows_left, n_mask, k_lo, k_hi,
                    BLOCK_N: tl.constexpr, BLOCK_M: tl.constexpr, BK: tl.constexpr,
                    PREQUANT: tl.constexpr, XS_UE8M0: tl.constexpr):
    """Same sum as _accumulate on the CUDA cores, for a few rows (BLOCK_M <= 8; rows_left of them are real): each
    weight tile is widened to FP32 once and every activation row is cast per 32 values; e4m3 x e4m3 products are exact
    in FP32, each 32-value block is summed in FP32 and scaled by its two powers of two, then added over the blocks."""
    kk = tl.arange(0, BK)
    blocks = tl.arange(0, BK // 32)
    cols = tl.arange(0, BLOCK_M)
    for k in range(k_lo, k_hi, BK):
        w = tl.load(w_rows + (k + kk)[None, :], mask=n_mask[:, None], other=0.0)
        w3 = tl.reshape(w.to(tl.float32), (BLOCK_N, BK // 32, 32))
        sw = _pow2_from_biased(tl.load(ws_rows[:, None] + (k // 32 + blocks)[None, :], mask=n_mask[:, None],
                                       other=127).to(tl.int32))
        for r in tl.static_range(BLOCK_M):
            live = r < rows_left
            if PREQUANT:
                q = tl.reshape(tl.load(x_base + r * stride_xm + k + kk, mask=live, other=0.0).to(tl.float32),
                               (BK // 32, 32))
                if XS_UE8M0:
                    sx = _pow2_from_biased(tl.load(xs_base + r * stride_xsm + k // 32 + blocks, mask=live,
                                                   other=127).to(tl.int32))
                else:
                    sx = tl.load(xs_base + r * stride_xsm + k // 32 + blocks, mask=live, other=1.0)
            else:
                xr = tl.reshape(tl.load(x_base + r * stride_xm + k + kk, mask=live, other=0.0).to(tl.float32),
                                (BK // 32, 32))
                q, sx = _quant_rows(xr)
                q = q.to(tl.float32)
            part = tl.sum(w3 * q[None, :, :], axis=2)
            contrib = tl.sum(part * sw * sx[None, :], axis=1)
            acc = tl.where(cols[None, :] == r, acc + contrib[:, None], acc)
    return acc


@triton.jit
def _k_range_sum(w_rows, ws_rows, x_rows, xs_rows, x_base, xs_base, stride_xm, stride_xsm, rows_left, n_mask, m_mask,
                 k_lo, k_hi, BLOCK_N: tl.constexpr, BLOCK_M: tl.constexpr, KSUB: tl.constexpr,
                 PREQUANT: tl.constexpr, XS_UE8M0: tl.constexpr, BF16: tl.constexpr, FMA: tl.constexpr):
    """One tile's FP32 sum over K in [k_lo, k_hi), from zero, in the selected MMA form."""
    acc = tl.zeros((BLOCK_N, BLOCK_M), dtype=tl.float32)
    if FMA:
        acc = _accumulate_fma(acc, w_rows, ws_rows, x_base, xs_base, stride_xm, stride_xsm, rows_left, n_mask, k_lo,
                              k_hi, BLOCK_N, BLOCK_M, 32 * KSUB, PREQUANT, XS_UE8M0)
    elif BF16:
        acc = _accumulate_bf16(acc, w_rows, ws_rows, x_rows, xs_rows, n_mask, m_mask, k_lo, k_hi,
                               BLOCK_N, BLOCK_M, 32 * KSUB, PREQUANT, XS_UE8M0)
    else:
        acc = _accumulate(acc, w_rows, ws_rows, x_rows, xs_rows, n_mask, m_mask, k_lo, k_hi, KSUB, PREQUANT, XS_UE8M0)
    return acc


@triton.jit
def _block32_gemm_kernel(
    x_ptr, xs_ptr, w_ptr, ws_ptr, out_ptr, part_ptr, count_ptr,
    M, N, K, K_CHUNK, N_TILES,
    stride_xm, stride_xg, stride_xsm, stride_xsg, stride_om, stride_og,
    SPLITS: tl.constexpr, SERIAL_SPLITS: tl.constexpr,
    BLOCK_N: tl.constexpr, BLOCK_M: tl.constexpr, KSUB: tl.constexpr,
    PREQUANT: tl.constexpr, XS_UE8M0: tl.constexpr, PREFETCH: tl.constexpr, BF16: tl.constexpr,
    FMA: tl.constexpr,
):
    """Grid (weight tiles, M tiles x SPLITS, G), or (weight tiles, M tiles, G) with SERIAL_SPLITS: each CTA then sums
    the SPLITS K chunks itself, each from zero and added in split order, which is the cross-CTA reduction's own
    order, so both give the same bits."""
    pid_n = tl.program_id(0)
    pid_mk = tl.program_id(1)
    g = tl.program_id(2)
    if SERIAL_SPLITS:
        pid_m = pid_mk
        pid_s = 0
    else:
        pid_m = pid_mk // SPLITS
        pid_s = pid_mk % SPLITS

    n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    m_offs = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    n_mask = n_offs < N
    m_mask = m_offs < M
    w_rows = w_ptr + (g * N + n_offs).to(tl.int64)[:, None] * K
    ws_rows = ws_ptr + (g * tl.cdiv(N, 32) + n_offs // 32) * (K // 32)
    x_rows = x_ptr + m_offs.to(tl.int64)[:, None] * stride_xm + g * stride_xg
    xs_rows = xs_ptr + m_offs.to(tl.int64) * stride_xsm + g * stride_xsg
    x_base = x_ptr + (pid_m * BLOCK_M).to(tl.int64) * stride_xm + g * stride_xg
    xs_base = xs_ptr + (pid_m * BLOCK_M).to(tl.int64) * stride_xsm + g * stride_xsg
    rows_left = M - pid_m * BLOCK_M

    k_begin = pid_s * K_CHUNK
    if PREFETCH:
        # The weights do not depend on the previous kernel: start pulling this CTA's slice into L2 before the
        # programmatic wait (and ahead of the pipelined loads). Rows past N prefetch the group's first row.
        prefetch_rows = w_ptr + (g * N + tl.where(n_mask, n_offs, 0)).to(tl.int64) * K
        for kl in range(0, K_CHUNK, 128):
            _prefetch_l2(prefetch_rows + k_begin + kl)
    _gdc_wait()
    if SERIAL_SPLITS:
        acc = tl.zeros((BLOCK_N, BLOCK_M), dtype=tl.float32)
        for s in range(SPLITS):
            acc += _k_range_sum(w_rows, ws_rows, x_rows, xs_rows, x_base, xs_base, stride_xm, stride_xsm, rows_left,
                                n_mask, m_mask, s * K_CHUNK, (s + 1) * K_CHUNK, BLOCK_N, BLOCK_M, KSUB, PREQUANT,
                                XS_UE8M0, BF16, FMA)
    else:
        acc = _k_range_sum(w_rows, ws_rows, x_rows, xs_rows, x_base, xs_base, stride_xm, stride_xsm, rows_left,
                           n_mask, m_mask, k_begin, k_begin + K_CHUNK, BLOCK_N, BLOCK_M, KSUB, PREQUANT, XS_UE8M0,
                           BF16, FMA)
    _gdc_launch()

    out_ptrs = out_ptr + m_offs.to(tl.int64)[None, :] * stride_om + g * stride_og + n_offs[:, None]
    out_mask = n_mask[:, None] & m_mask[None, :]
    if SPLITS == 1 or SERIAL_SPLITS:
        tl.store(out_ptrs, acc.to(tl.bfloat16), mask=out_mask)
    else:
        # Partials [G, SPLITS, M, N]; the last CTA of the (group, M tile, weight tile) sums them in split order.
        part_base = part_ptr + ((g * SPLITS).to(tl.int64) * M) * N
        part_ptrs = part_base + m_offs.to(tl.int64)[None, :] * N + n_offs[:, None]
        tl.store(part_ptrs + (pid_s * M).to(tl.int64) * N, acc, mask=out_mask)
        tl.debug_barrier()
        counter = count_ptr + ((g * tl.cdiv(M, BLOCK_M) + pid_m) * N_TILES + pid_n)
        arrived = tl.atomic_add(counter, 1, sem="acq_rel", scope="gpu")
        if arrived == SPLITS - 1:
            total = tl.zeros((BLOCK_N, BLOCK_M), dtype=tl.float32)
            for s in range(SPLITS):
                total += tl.load(part_ptrs + (s * M).to(tl.int64) * N, mask=out_mask, other=0.0,
                                 cache_modifier=".cg")
            tl.store(out_ptrs, total.to(tl.bfloat16), mask=out_mask)
            tl.atomic_xchg(counter, 0, sem="relaxed", scope="gpu")


@triton.jit
def _block32_streamk_kernel(
    x_ptr, xs_ptr, w_ptr, ws_ptr, out_ptr, part_ptr, count_ptr,
    M, N, K, N_TILES, ITERS_PER_TILE, TOTAL_ITERS, MAX_SEGS,
    stride_xm, stride_xg, stride_xsm, stride_xsg, stride_om, stride_og,
    BLOCK_N: tl.constexpr, BLOCK_M: tl.constexpr, KSUB: tl.constexpr,
    PREQUANT: tl.constexpr, XS_UE8M0: tl.constexpr, BF16: tl.constexpr, FMA: tl.constexpr,
):
    """Stream-K over (group, weight tile, K iteration) for one M tile: program p takes iterations
    [p T / P, (p + 1) T / P) of the T = tiles x ITERS_PER_TILE in tile order, so every SM streams the same number of
    weight bytes whatever the tile count. A tile finished inside one program is written directly; a tile shared by
    several programs collects one FP32 partial per program (its segment) and the last to arrive adds them in segment
    order, writes BF16 and re-arms the tile's counter."""
    p = tl.program_id(0)
    programs = tl.num_programs(0)
    m_offs = tl.arange(0, BLOCK_M)
    m_mask = m_offs < M
    cur = (p * TOTAL_ITERS) // programs
    end = ((p + 1) * TOTAL_ITERS) // programs
    _gdc_wait()
    while cur < end:
        tile = cur // ITERS_PER_TILE
        it0 = cur - tile * ITERS_PER_TILE
        it1 = tl.minimum(ITERS_PER_TILE, it0 + end - cur)
        g = tile // N_TILES
        n_offs = (tile - g * N_TILES) * BLOCK_N + tl.arange(0, BLOCK_N)
        n_mask = n_offs < N
        w_rows = w_ptr + (g * N + n_offs).to(tl.int64)[:, None] * K
        ws_rows = ws_ptr + (g * tl.cdiv(N, 32) + n_offs // 32) * (K // 32)
        x_rows = x_ptr + m_offs.to(tl.int64)[:, None] * stride_xm + g * stride_xg
        xs_rows = xs_ptr + m_offs.to(tl.int64) * stride_xsm + g * stride_xsg
        acc = tl.zeros((BLOCK_N, BLOCK_M), dtype=tl.float32)
        if FMA:
            acc = _accumulate_fma(acc, w_rows, ws_rows, x_ptr + g * stride_xg, xs_ptr + g * stride_xsg, stride_xm,
                                  stride_xsm, M, n_mask, it0 * 32 * KSUB, it1 * 32 * KSUB, BLOCK_N, BLOCK_M,
                                  32 * KSUB, PREQUANT, XS_UE8M0)
        elif BF16:
            acc = _accumulate_bf16(acc, w_rows, ws_rows, x_rows, xs_rows, n_mask, m_mask, it0 * 32 * KSUB,
                                   it1 * 32 * KSUB, BLOCK_N, BLOCK_M, 32 * KSUB, PREQUANT, XS_UE8M0)
        else:
            acc = _accumulate(acc, w_rows, ws_rows, x_rows, xs_rows, n_mask, m_mask, it0 * 32 * KSUB,
                              it1 * 32 * KSUB, KSUB, PREQUANT, XS_UE8M0)
        out_ptrs = out_ptr + m_offs.to(tl.int64)[None, :] * stride_om + g * stride_og + n_offs[:, None]
        out_mask = n_mask[:, None] & m_mask[None, :]
        if (it0 == 0) & (it1 == ITERS_PER_TILE):
            tl.store(out_ptrs, acc.to(tl.bfloat16), mask=out_mask)
        else:
            # Programs holding the tile's first and last iterations (program q covers iteration i iff
            # q = ceil((i + 1) P / T) - 1).
            first = ((tile * ITERS_PER_TILE + 1) * programs + TOTAL_ITERS - 1) // TOTAL_ITERS - 1
            last = ((tile + 1) * ITERS_PER_TILE * programs + TOTAL_ITERS - 1) // TOTAL_ITERS - 1
            slots = part_ptr + (tile * MAX_SEGS).to(tl.int64) * (BLOCK_N * BLOCK_M) \
                + tl.arange(0, BLOCK_N)[:, None] * BLOCK_M + m_offs[None, :]
            tl.store(slots + (p - first) * (BLOCK_N * BLOCK_M), acc)
            tl.debug_barrier()
            arrived = tl.atomic_add(count_ptr + tile, 1, sem="acq_rel", scope="gpu")
            if arrived == last - first:
                total = tl.zeros((BLOCK_N, BLOCK_M), dtype=tl.float32)
                for s in range(0, last - first + 1):
                    total += tl.load(slots + s * (BLOCK_N * BLOCK_M), cache_modifier=".cg")
                tl.store(out_ptrs, total.to(tl.bfloat16), mask=out_mask)
                tl.atomic_xchg(count_ptr + tile, 0, sem="relaxed", scope="gpu")
        cur = (tile + 1) * ITERS_PER_TILE
    _gdc_launch()


@triton.jit
def _fake_quant_kernel(x_ptr, xs_ptr, y_ptr, M, K, stride_xm, stride_xg, stride_xsm, stride_xsg,
                       BLOCK_R: tl.constexpr, PREQUANT: tl.constexpr, XS_UE8M0: tl.constexpr):
    """y [G, M, K] BF16 = the block-32 FP8 activation values (codes x scales), exact in BF16: from BF16 rows through
    the checkpoint's cast, or from prequantized codes and scales."""
    rows = tl.program_id(0) * BLOCK_R + tl.arange(0, BLOCK_R)
    k = tl.program_id(1) * 32
    g = tl.program_id(2)
    mask = rows < M
    kb = tl.arange(0, 32)
    x_ptrs = x_ptr + rows.to(tl.int64)[:, None] * stride_xm + g * stride_xg + (k + kb)[None, :]
    if PREQUANT:
        q = tl.load(x_ptrs, mask=mask[:, None], other=0.0)
        xs_ptrs = xs_ptr + rows.to(tl.int64) * stride_xsm + g * stride_xsg + k // 32
        if XS_UE8M0:
            sx = _pow2_from_biased(tl.load(xs_ptrs, mask=mask, other=127).to(tl.int32))
        else:
            sx = tl.load(xs_ptrs, mask=mask, other=1.0)
    else:
        q, sx = _quant_rows(tl.load(x_ptrs, mask=mask[:, None], other=0.0).to(tl.float32))
    y = (q.to(tl.float32) * sx[:, None]).to(tl.bfloat16)
    tl.store(y_ptr + (g * M + rows.to(tl.int64))[:, None] * K + (k + kb)[None, :], y, mask=mask[:, None])


@triton.jit
def _dequant_weight_kernel(w_ptr, ws_ptr, y_ptr, N, K, BLOCK_K: tl.constexpr):
    """y [G, N, K] BF16 = e4m3 weights x their UE8M0 32 x 32 block scales (exact in BF16); one program per (group,
    32-row block) and BLOCK_K columns (BLOCK_K divides K)."""
    g = tl.program_id(0)
    nb = tl.program_id(1)
    n = nb * 32 + tl.arange(0, 32)
    k = tl.program_id(2) * BLOCK_K + tl.arange(0, BLOCK_K)
    mask = (n < N)[:, None]
    rows = (g * N + n).to(tl.int64)[:, None] * K
    w = tl.load(w_ptr + rows + k[None, :], mask=mask, other=0.0).to(tl.float32)
    scale_row = ws_ptr + (g * tl.cdiv(N, 32) + nb).to(tl.int64) * (K // 32)
    sw = _pow2_from_biased(tl.load(scale_row + tl.program_id(2) * (BLOCK_K // 32)
                                   + tl.arange(0, BLOCK_K // 32)).to(tl.int32))
    y = tl.reshape(tl.reshape(w, (32, BLOCK_K // 32, 32)) * sw[None, :, None], (32, BLOCK_K))
    tl.store(y_ptr + rows + k[None, :], y.to(tl.bfloat16), mask=mask)


@functools.cache
def _max_segments(tiles: int, iters: int, programs: int) -> int:
    """Most stream-K programs meeting one tile (program q covers iteration i iff q = ceil((i + 1) P / T) - 1)."""
    total = tiles * iters
    first = [((t * iters + 1) * programs + total - 1) // total - 1 for t in range(tiles)]
    last = [((t + 1) * iters * programs + total - 1) // total - 1 for t in range(tiles)]
    return max(b - a + 1 for a, b in zip(first, last))


def _launch_options() -> dict:
    """launch_pdl when the engine's programmatic-dependent-launch switch (RESIN_M_PDL, lane_m.pdl_enabled) is on."""
    from resin_models_cuda.deepseek_v41.lane_m import pdl_enabled

    return {"launch_pdl": True} if pdl_enabled() else {}


class Block32Config(NamedTuple):
    block_n: int    # weight rows per CTA
    block_m: int    # activation rows per CTA (>= 16; the CUDA-core form takes 1-8)
    splits: int     # K splits (FP32 partials) when one M tile covers every row (swap-AB path)
    ksub: int       # 32-K scale blocks per loop iteration
    num_warps: int
    num_stages: int
    dequant: bool = False  # many rows: block-32 values and weights widened to BF16 copies, DeepGEMM's bf16_gemm_nt
    prefetch: bool = False  # L2 prefetch of the CTA's weight slice before the programmatic wait (swap-AB path)
    streamk: int = 0  # > 0: stream-K over (tile, K iteration) with streamk programs per SM (one M tile), splits unused
    bf16: bool = False  # swap-AB / stream-K with BF16 MMA on dequantized operands, 32 * ksub K per dot
    fma: bool = False  # swap-AB / stream-K on the CUDA cores (block_m <= 8 rows), 32 * ksub K per step


# Above this many rows the swap-AB kernels (every CTA casts its own copy of the activation tile, the weight tile is
# re-read per 64-row M tile) lose to GEMMs that cast once.
SWAP_AB_MAX_ROWS = 64


def plan(m: int, n: int, k: int, groups: int, num_sms: int) -> Block32Config:
    """Tile sizes, MMA form and work split for one call, chosen from kar/bench/k3_tune.py runs at the engine's
    projections:
      * weight tiles of 64 rows when the whole output is narrow (N x G <= 2048) or, for <= 16 rows, K is short
        (<= 1280); else 128;
      * BF16 MMA with 128 K per dot for <= 16 rows on 64-row tiles or grouped calls; otherwise FP8 with per-32
        promotion;
      * stream-K (two programs per SM, two FP8 dots per iteration) when the tiles fill between one and two waves and
        the last wave is less than 60 % full; otherwise K splits while the CTAs stay within three per SM and each
        split keeps >= 256 K."""
    if m > SWAP_AB_MAX_ROWS:
        return Block32Config(128, 128, 1, 1, 8, 3, dequant=True)
    block_m = max(16, triton.next_power_of_2(m))
    few_rows = block_m == 16
    block_n = 64 if n * groups <= 2048 or (few_rows and k <= 1280) else 128
    tiles = triton.cdiv(n, block_n) * groups
    bf16 = few_rows and (block_n == 64 or groups > 1)
    ksub = 4 if bf16 and k % 128 == 0 else 1
    stages = 3 if bf16 else 4
    waves = tiles / num_sms
    if 1 < waves < 2 and waves - 1 < 0.6:
        if not bf16 and k % 64 == 0:
            ksub = 2  # two FP8 dots per stream-K iteration
        return Block32Config(block_n, block_m, 1, ksub, 4, stages, streamk=2, bf16=bf16)
    return Block32Config(block_n, block_m, _k_splits(tiles, k, ksub, num_sms), ksub, 4, stages, bf16=bf16)


def _k_splits(tiles: int, k: int, ksub: int, num_sms: int) -> int:
    """K splits (powers of two) while the CTAs stay within three per SM and each split keeps >= 256 K in whole
    ksub-block steps."""
    splits = 1
    while (tiles * splits * 2 <= 3 * num_sms and k % (splits * 2 * 32 * ksub) == 0
           and k // (splits * 2) >= 256):
        splits *= 2
    return splits


# Row-count invariant projections (Fp8Block32Gemm(invariant=...)) run one config for every row count, so each output
# element is the same sequence of FP32 operations whatever other rows share the call:
#   split       plan()'s K split count for one tile of INVARIANT_BLOCK_M rows, partials added in split order
#   sequential  no split: all of K in order in one CTA, the per-element order of the checkpoint's TileLang fp8_gemm
INVARIANT_ORDERS = ("split", "sequential")
INVARIANT_BLOCK_M = 64
# Invariant calls over several M tiles keep the cross-CTA split-K while the (M tile, weight tile) pairs stay below
# this many per SM; past it each CTA adds the same splits itself (same bits, no FP32 partials).
CROSS_CTA_SPLIT_MAX_TILES_PER_SM = 2


def invariant_plan(n: int, k: int, groups: int, num_sms: int, order: str = "split") -> Block32Config:
    """The one config of a row-count invariant projection: FP8 MMA with per-32 promotion, INVARIANT_BLOCK_M rows per
    tile, the weight tile plan() picks for that many rows, no stream-K, and the K splits of `order`
    (INVARIANT_ORDERS). Nothing in it depends on the row count."""
    if order not in INVARIANT_ORDERS:
        raise ValueError(f"invariant order must be one of {', '.join(INVARIANT_ORDERS)}, got {order!r}")
    block_n = 64 if n * groups <= 2048 else 128
    tiles = triton.cdiv(n, block_n) * groups
    splits = _k_splits(tiles, k, 1, num_sms) if order == "split" else 1
    return Block32Config(block_n, INVARIANT_BLOCK_M, splits, 1, 4, 4)


class Fp8Block32Gemm:
    """One block-32 FP8 projection: e4m3 weights [G, N, K] (or [N, K]) with UE8M0 block scales [G, ceil(N/32), K/32]
    (float8_e8m0fnu or uint8 bytes), kept in the checkpoint layout. Owns the split-K arrival counters.

    invariant None plans every call by its row count (plan()); an INVARIANT_ORDERS value runs invariant_plan()'s one
    config at every row count, so a row's output does not depend on the other rows in the call. num_sms defaults to
    the weight's device."""

    def __init__(self, weight: torch.Tensor, scale: torch.Tensor, invariant: str | None = None,
                 num_sms: int | None = None):
        if weight.dim() == 2:
            weight, scale = weight.unsqueeze(0), scale.unsqueeze(0)
        groups, n, k = weight.shape
        if weight.dtype != torch.float8_e4m3fn or k % 32:
            raise ValueError("block-32 FP8 projections need e4m3 weights with K % 32 == 0")
        if scale.shape != (groups, (n + 31) // 32, k // 32):
            raise ValueError(f"weight scale shape {tuple(scale.shape)} does not match weight {tuple(weight.shape)}")
        self.weight = weight.contiguous()
        self.scale = scale.contiguous().view(torch.uint8)
        self.groups, self.n, self.k = groups, n, k
        self.num_sms = num_sms or torch.cuda.get_device_properties(weight.device).multi_processor_count
        self.invariant = invariant
        self.invariant_config = invariant_plan(n, k, groups, self.num_sms, invariant) if invariant else None
        slots = groups * triton.cdiv(n, 64)
        if invariant:  # cross-CTA split-K over several M tiles (CROSS_CTA_SPLIT_MAX_TILES_PER_SM)
            slots = max(slots, CROSS_CTA_SPLIT_MAX_TILES_PER_SM * self.num_sms)
        self.counters = torch.zeros(slots, dtype=torch.int32, device=weight.device)

    def __call__(self, x: torch.Tensor, x_scale: torch.Tensor | None = None,
                 config: Block32Config | None = None) -> torch.Tensor:
        """x BF16 [..., G, K] (or [..., K] when G = 1; any row stride, K contiguous) -> BF16 [..., G, N]. With x_scale,
        x holds e4m3 values and x_scale their per-32 scales (fp32, or UE8M0 bytes / float8_e8m0fnu) [..., G, K/32].
        `config` overrides plan() or invariant_plan() (tuning)."""
        groups, n, k = self.groups, self.n, self.k
        if x.shape[-1] != k or (groups > 1 and x.shape[-2] != groups):
            raise ValueError(f"input {tuple(x.shape)} does not match weights [{groups}, {n}, {k}]")
        out_shape = (*x.shape[:-1], n)
        rows = x.reshape(-1, groups, k)
        if rows.stride(-1) != 1:
            rows = rows.contiguous()
        m = rows.shape[0]
        out = torch.empty(m, groups, n, dtype=torch.bfloat16, device=x.device)
        if m == 0:
            return out.view(out_shape)
        prequant = x_scale is not None
        if prequant:
            if rows.dtype != torch.float8_e4m3fn:
                raise TypeError("prequantized inputs are e4m3 values")
            xs = x_scale.reshape(m, groups, k // 32)
            xs_ue8m0 = xs.dtype in _UE8M0_DTYPES
            xs = xs.view(torch.uint8) if xs_ue8m0 else xs.float()
        else:
            if rows.dtype != torch.bfloat16:
                raise TypeError("projection inputs are BF16 (or e4m3 with x_scale)")
            xs, xs_ue8m0 = rows, False  # unused
        cfg = config or self.invariant_config or plan(m, n, k, groups, self.num_sms)
        m_tiles, n_tiles = triton.cdiv(m, cfg.block_m), triton.cdiv(n, cfg.block_n)
        if self.invariant:
            if cfg.dequant or cfg.streamk:
                raise ValueError("row-count invariant calls run the split-K kernel (no dequant or stream-K config)")
            # The split count is the config's at every row count. Over several M tiles the splits run in one CTA once
            # the (M tile, weight tile) pairs fill CROSS_CTA_SPLIT_MAX_TILES_PER_SM per SM: same sums, same order.
            splits = cfg.splits
            serial = splits > 1 and m_tiles * n_tiles * groups >= CROSS_CTA_SPLIT_MAX_TILES_PER_SM * self.num_sms
        else:
            if cfg.dequant:
                return self._dequant_path(rows, xs, xs_ue8m0, prequant, out, cfg).view(out_shape)
            if cfg.streamk and m_tiles == 1:
                return self._streamk_path(rows, xs, xs_ue8m0, prequant, out, cfg).view(out_shape)
            splits, serial = (cfg.splits if m_tiles == 1 else 1), False
        if k % (splits * 32 * cfg.ksub):
            raise ValueError(f"K = {k} does not split into {splits} x {cfg.ksub} scale blocks")
        cross = splits > 1 and not serial
        if cross and m_tiles * n_tiles * groups > self.counters.numel():
            raise ValueError("split-K over these tiles needs more arrival counters than the projection holds")
        part = torch.empty(groups, splits, m, n, dtype=torch.float32, device=x.device) if cross else out
        grid = (n_tiles, m_tiles * (splits if cross else 1), groups)
        _block32_gemm_kernel[grid](
            rows, xs, self.weight, self.scale, out, part, self.counters,
            m, n, k, k // splits, n_tiles,
            rows.stride(0), rows.stride(1), xs.stride(0) if prequant else 0, xs.stride(1) if prequant else 0,
            out.stride(0), out.stride(1),
            SPLITS=splits, SERIAL_SPLITS=serial, BLOCK_N=cfg.block_n, BLOCK_M=cfg.block_m,
            KSUB=cfg.ksub, PREQUANT=prequant, XS_UE8M0=xs_ue8m0, PREFETCH=cfg.prefetch, BF16=cfg.bf16, FMA=cfg.fma,
            num_warps=cfg.num_warps, num_stages=cfg.num_stages, **_launch_options(),
        )
        return out.view(out_shape)

    def _dequant_path(self, rows, xs, xs_ue8m0, prequant, out, cfg):
        """BF16 copies of the block-32 activation values and of the scaled weights, then DeepGEMM's bf16_gemm_nt per
        group (cuBLASLt, or DeepGEMM's sm90 kernel under its deterministic mode; FP32 accumulation either way): the
        same math, at BF16 tensor-core rate for many rows."""
        import deep_gemm

        m, groups, k = rows.shape
        n = self.n
        values = torch.empty(groups, m, k, dtype=torch.bfloat16, device=rows.device)
        _fake_quant_kernel[(triton.cdiv(m, 64), k // 32, groups)](
            rows, xs, values, m, k, rows.stride(0), rows.stride(1),
            xs.stride(0) if prequant else 0, xs.stride(1) if prequant else 0,
            BLOCK_R=64, PREQUANT=prequant, XS_UE8M0=xs_ue8m0, num_warps=4,
        )
        weight = torch.empty(groups, n, k, dtype=torch.bfloat16, device=rows.device)
        block_k = 128 if k % 128 == 0 else 32  # K % 32 == 0 is checked at construction
        _dequant_weight_kernel[(groups, triton.cdiv(n, 32), k // block_k)](
            self.weight, self.scale, weight, n, k, BLOCK_K=block_k, num_warps=4,
        )
        if groups == 1 and n % 16 == 0:
            deep_gemm.bf16_gemm_nt(values[0], weight[0], out.view(m, n))
            return out
        # DeepGEMM writes rows with a 32-byte aligned stride: stage per group, then copy into [M, G, N].
        width = triton.cdiv(n, 16) * 16
        staged = torch.empty(groups, m, width, dtype=torch.bfloat16, device=rows.device)
        for g in range(groups):
            deep_gemm.bf16_gemm_nt(values[g], weight[g], staged[g].as_strided((m, n), (width, 1)))
        out.copy_(staged[..., :n].transpose(0, 1))
        return out

    def _streamk_path(self, rows, xs, xs_ue8m0, prequant, out, cfg):
        m, groups, k = rows.shape
        n_tiles = triton.cdiv(self.n, cfg.block_n)
        tiles = groups * n_tiles
        if tiles > self.counters.numel():
            raise ValueError("stream-K tiles narrower than 64 rows need more arrival counters")
        if k % (32 * cfg.ksub):
            raise ValueError(f"K = {k} does not split into {cfg.ksub}-block iterations")
        iters = k // (32 * cfg.ksub)
        total = tiles * iters
        programs = min(cfg.streamk * self.num_sms, total)
        max_segs = _max_segments(tiles, iters, programs)
        part = torch.empty(tiles * max_segs * cfg.block_n * cfg.block_m, dtype=torch.float32, device=rows.device)
        _block32_streamk_kernel[(programs,)](
            rows, xs, self.weight, self.scale, out, part, self.counters,
            m, self.n, k, n_tiles, iters, total, max_segs,
            rows.stride(0), rows.stride(1), xs.stride(0) if prequant else 0, xs.stride(1) if prequant else 0,
            out.stride(0), out.stride(1),
            BLOCK_N=cfg.block_n, BLOCK_M=cfg.block_m, KSUB=cfg.ksub, PREQUANT=prequant, XS_UE8M0=xs_ue8m0,
            BF16=cfg.bf16, FMA=cfg.fma, num_warps=cfg.num_warps, num_stages=cfg.num_stages, **_launch_options(),
        )
        return out
