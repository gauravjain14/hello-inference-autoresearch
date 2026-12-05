"""K1 seed: DeepSeek-V4.1 sparse MLA attention over the native FP8 / FP4 cache rows, in Triton.

One CTA per (query row, key split): the 64 heads are the M of every dot. Features are kept as two 256-wide planes,
even and odd elements, because that is how both cache formats unpack without shuffles (an FP8 row read as uint16
words: low byte = even element, high byte = odd; an FP4 row: low nibble = even, high nibble = odd), and because the
RoPE pairs (448 + 2j, 449 + 2j) then sit at the same column (224 + j) of the two planes, so Q-RoPE and the inverse
RoPE are elementwise. Q.K^T = Qe.Ke^T + Qo.Ko^T, O = [P.Ke | P.Ko].

Per key tile (BK keys): indices -> row addresses (page = i // tokens, slot = i % tokens, any page stride / offset),
gather the bytes, dequantize exactly to BF16 in registers by bit construction (e4m3 / e2m1 bits placed in an fp32
then scaled by powers of two: exact, subnormals included; one scale per block broadcast over a [BK, blocks, j]
view), mask -1 keys (zero row, -inf score), FP32 S, FP32 online softmax (exp2 with scale * log2 e folded in),
P rounded to BF16, FP32 P.V. Window keys (FP8) then extra keys (FP4, FP8 draft or none: a constexpr), one softmax.

Q-RoPE runs in the prologue (fp32, rounded to BF16) and goes through a per-row workspace: written, then re-loaded,
so the compiler treats Q as a loaded operand (shared memory on Hopper) instead of a register operand (64 KB of
registers per warpgroup). All splits of a row write the same bytes there before reading them back (a benign race:
identical values).

The Q.K^T dots sit in runtime-true branches (UNCHAIN): Triton gives a dot whose result reaches another dot ("chained",
as in flash attention) all warps along M; with M = 64 heads and 8 warps that makes both warpgroups compute the same S.
Hidden from that heuristic, the two warpgroups split the keys instead: in the sm_90a build this turns 128
duplicated m64n16 wgmmas per tile into 64 distinct ones (timings: docs/lane_k_notes.md).

Split-KV for small row counts: FP32 (m, l, acc) partials and a combine kernel; with one split the epilogue (sink,
normalization, BF16, inverse RoPE in fp32, BF16) runs in the main kernel. Each split's online softmax rounds P to BF16
against that split's running max, so the bits of a row depend on the key partition. The partition of a decode-sized
call therefore comes from its key tiles and the runner's largest decode call alone (`_select_plan`), never from the
call's own row count: a row gives the same bits however many other rows share the call (batch-invariant decode).
PDL (sm_90+, Triton >= 3.4): griddepcontrol.wait before the first read of inputs, launch_dependents after the main
loop.
"""
import os

import torch
import triton
import triton.language as tl

try:  # Triton >= 3.4: programmatic dependent launch primitives
    from triton.language.extra.cuda import gdc_launch_dependents as _gdc_launch, gdc_wait as _gdc_wait
    _HAS_PDL = True
except Exception:  # noqa: BLE001
    _HAS_PDL = False

    @triton.jit
    def _gdc_wait():
        pass

    @triton.jit
    def _gdc_launch():
        pass

LOG2E = 1.4426950408889634
_P120 = tl.constexpr(2.0 ** 120)
_P126 = tl.constexpr(2.0 ** 126)


@triton.jit
def _e4m3_bits_to_f32(b):
    """uint32 holding an e4m3 byte -> fp32 value * 2^-120 (exact, subnormals included)."""
    return (((b & 0x80) << 24) | ((b & 0x7F) << 20)).to(tl.float32, bitcast=True)


@triton.jit
def _e2m1_bits_to_f32(n):
    """uint32 holding an e2m1 nibble -> fp32 value * 2^-126 (exact)."""
    return (((n & 8) << 28) | ((n & 7) << 22)).to(tl.float32, bitcast=True)


@triton.jit
def _gather_words(cache, idx, valid, page_stride, row_stride,
                  TOK: tl.constexpr, FP4: tl.constexpr, BK: tl.constexpr):
    """Issue the 128-bit gathers of BK 16-byte-aligned cache rows as raw uint32 words -> (payload [BK, 64 | 128],
    scales [BK, 8 | 4]). Nothing here consumes the words, so the loads stay in flight until _dequant_words reads them
    (the PREFETCH pipeline issues tile t+1's gathers before tile t's math). Invalid keys read nothing (zero words)."""
    safe = tl.where(valid, idx, 0)
    base = (safe // TOK).to(tl.int64) * page_stride + (safe % TOK).to(tl.int64) * row_stride
    b32 = tl.multiple_of(base, 16) // 4
    c32 = cache.to(tl.pointer_type(tl.uint32))
    if FP4:   # 64 words = 256 bytes of packed e2m1 pairs, then 8 words = 32 e4m3 block scales
        w_raw = tl.load(c32 + b32[:, None] + tl.arange(0, 64)[None, :], mask=valid[:, None], other=0)
        s_raw = tl.load(c32 + b32[:, None] + 64 + tl.arange(0, 8)[None, :], mask=valid[:, None], other=0)
    else:     # 128 words = 512 e4m3 bytes, then 4 words = 16 e8m0 block exponents
        w_raw = tl.load(c32 + b32[:, None] + tl.arange(0, 128)[None, :], mask=valid[:, None], other=0)
        s_raw = tl.load(c32 + b32[:, None] + 128 + tl.arange(0, 4)[None, :], mask=valid[:, None], other=0)
    return w_raw, s_raw


@triton.jit
def _dequant_words(w_raw, s_raw, FP4: tl.constexpr, BK: tl.constexpr):
    """Raw words from _gather_words -> exact (even plane, odd plane), each [BK, 256] BF16 (the VEC32 dequant)."""
    shifts = (tl.arange(0, 4) * 8).to(tl.uint32)
    if FP4:
        raw = tl.reshape((w_raw[:, :, None] >> shifts[None, None, :]) & 0xFF, (BK, 32, 8))
        sb = tl.reshape((s_raw[:, :, None] >> shifts[None, None, :]) & 0xFF, (BK, 32))
        scale = (_e4m3_bits_to_f32(sb) * _P120)[:, :, None]                      # exact e4m3 scale
        ke = tl.reshape(_e2m1_bits_to_f32(raw & 15) * _P126 * scale, (BK, 256))
        ko = tl.reshape(_e2m1_bits_to_f32(raw >> 4) * _P126 * scale, (BK, 256))
    else:
        lo = tl.reshape(tl.join(w_raw & 0xFF, (w_raw >> 16) & 0xFF), (BK, 16, 16))
        hi = tl.reshape(tl.join((w_raw >> 8) & 0xFF, (w_raw >> 24) & 0xFF), (BK, 16, 16))
        eb = tl.reshape((s_raw[:, :, None] >> shifts[None, None, :]) & 0xFF, (BK, 16))
        scale = (eb << 23).to(tl.float32, bitcast=True)[:, :, None]              # 2^(e - 127)
        ke = tl.reshape(_e4m3_bits_to_f32(lo) * _P120 * scale, (BK, 256))
        ko = tl.reshape(_e4m3_bits_to_f32(hi) * _P120 * scale, (BK, 256))
    return ke.to(tl.bfloat16), ko.to(tl.bfloat16)


@triton.jit
def _load_kv(cache, idx, valid, page_stride, row_stride,
             TOK: tl.constexpr, FP4: tl.constexpr, ALIGN: tl.constexpr, BK: tl.constexpr,
             VEC32: tl.constexpr = False):
    """Gather BK cache rows and dequantize them exactly -> (even plane, odd plane), each [BK, 256] BF16.
    Invalid keys read nothing and come out as zero rows."""
    if VEC32 and ALIGN:
        # 128-bit coalesced uint32 loads (_gather_words), dequantized from the words (_dequant_words).
        w_raw, s_raw = _gather_words(cache, idx, valid, page_stride, row_stride, TOK, FP4, BK)
        ke, ko = _dequant_words(w_raw, s_raw, FP4, BK)
    else:
        safe = tl.where(valid, idx, 0)
        base = (safe // TOK).to(tl.int64) * page_stride + (safe % TOK).to(tl.int64) * row_stride
        if ALIGN:
            base = tl.multiple_of(base, 16)
        m3 = valid[:, None, None]
        if FP4:
            blk = tl.arange(0, 32)                                                   # 32 blocks of 16 values = 8 bytes
            v3 = (blk * 8)[:, None] + tl.arange(0, 8)[None, :]
            raw = tl.load(cache + base[:, None, None] + v3[None, :, :], mask=m3, other=0).to(tl.uint32)
            sb = tl.load(cache + base[:, None] + 256 + blk[None, :], mask=valid[:, None], other=0).to(tl.uint32)
            scale = (_e4m3_bits_to_f32(sb) * _P120)[:, :, None]                      # exact e4m3 scale
            ke = tl.reshape(_e2m1_bits_to_f32(raw & 15) * _P126 * scale, (BK, 256))
            ko = tl.reshape(_e2m1_bits_to_f32(raw >> 4) * _P126 * scale, (BK, 256))
        else:
            blk = tl.arange(0, 16)                                                   # 16 blocks of 32 values = 16 words
            w3 = (blk * 16)[:, None] + tl.arange(0, 16)[None, :]
            if ALIGN:
                words = tl.load(cache.to(tl.pointer_type(tl.uint16)) + (base // 2)[:, None, None] + w3[None, :, :],
                                mask=m3, other=0).to(tl.uint32)
                lo = words & 0xFF
                hi = words >> 8
                eb = tl.load(cache + base[:, None] + 512 + blk[None, :], mask=valid[:, None], other=0).to(tl.uint32)
            else:
                lo = tl.load(cache + base[:, None, None] + 2 * w3[None, :, :], mask=m3, other=0).to(tl.uint32)
                hi = tl.load(cache + base[:, None, None] + 2 * w3[None, :, :] + 1, mask=m3, other=0).to(tl.uint32)
                eb = tl.load(cache + base[:, None] + 512 + blk[None, :], mask=valid[:, None], other=0).to(tl.uint32)
            scale = (eb << 23).to(tl.float32, bitcast=True)[:, :, None]              # 2^(e - 127)
            ke = tl.reshape(_e4m3_bits_to_f32(lo) * _P120 * scale, (BK, 256))
            ko = tl.reshape(_e4m3_bits_to_f32(hi) * _P120 * scale, (BK, 256))
        ke = ke.to(tl.bfloat16)
        ko = ko.to(tl.bfloat16)
    return ke, ko


@triton.jit
def _attend_tile(qe, qo, ke, ko, valid, m, l, acc_e, acc_o, qk_scale, rt_nz,
                 H: tl.constexpr, UNCHAIN: tl.constexpr):
    if UNCHAIN:
        # Each half in its own runtime-true branch (rt_nz != 0 always), summed after: the chained-dot heuristic
        # sees neither the P.V dot downstream nor a dot feeding a dot (an add of two dots is folded into one chain).
        s = tl.zeros([H, ke.shape[0]], tl.float32)
        s2 = tl.zeros([H, ke.shape[0]], tl.float32)
        if rt_nz != 0:
            s = tl.dot(qe, tl.trans(ke))
        if rt_nz != 0:
            s2 = tl.dot(qo, tl.trans(ko))
        s = s + s2
    else:
        s = tl.dot(qe, tl.trans(ke))
        s = tl.dot(qo, tl.trans(ko), s)
    s = tl.where(valid[None, :], s * qk_scale, float("-inf"))
    m_new = tl.maximum(m, tl.max(s, 1))
    alpha = tl.exp2(m - m_new)
    p = tl.exp2(s - m_new[:, None])
    l = l * alpha + tl.sum(p, 1)
    pb = p.to(tl.bfloat16)
    acc_e = tl.dot(pb, ke, acc_e * alpha[:, None])
    acc_o = tl.dot(pb, ko, acc_o * alpha[:, None])
    return m_new, l, acc_e, acc_o


@triton.jit
def _finish_store(acc_e, acc_o, denom, out, r, h, c, cs_row, cos_sin, H: tl.constexpr):
    """acc / denom -> BF16 -> inverse RoPE (fp32) on the tail -> BF16, stored as interleaved (even, odd) pairs."""
    oe = (acc_e / denom[:, None]).to(tl.bfloat16).to(tl.float32)
    oo = (acc_o / denom[:, None]).to(tl.bfloat16).to(tl.float32)
    tail = c >= 224
    cs = tl.load(cos_sin + cs_row + (c - 224), mask=tail, other=1.0)[None, :]
    sn = tl.load(cos_sin + cs_row + 32 + (c - 224), mask=tail, other=0.0)[None, :]
    re = oe * cs + oo * sn
    im = oo * cs - oe * sn
    lo = re.to(tl.bfloat16).to(tl.uint16, bitcast=True).to(tl.uint32)
    hi = im.to(tl.bfloat16).to(tl.uint16, bitcast=True).to(tl.uint32)
    tl.store(out + r.to(tl.int64) * (H * 256) + h[:, None] * 256 + c[None, :], lo | (hi << 16))


@triton.jit
def _k1_main(q, q_s0, q_s1, pos, cos_sin, cs_s0, qr,
             win, win_ps, win_rs, widx, wi_s0, wi_s1, W,
             ext, ext_ps, ext_rs, eidx, ei_s0, ei_s1, E,
             sink, out, part_acc, part_ml,
             NWT, NT, TPS, n_split, qk_scale, rt_nz,
             H: tl.constexpr, USE_QR: tl.constexpr,
             WTOK: tl.constexpr, ETOK: tl.constexpr, EXT: tl.constexpr, WP2: tl.constexpr, EP2: tl.constexpr,
             WALIGN: tl.constexpr, EALIGN: tl.constexpr,
             SPLIT: tl.constexpr, BK: tl.constexpr, UNCHAIN: tl.constexpr, PDL: tl.constexpr,
             VEC32: tl.constexpr = False, PREFETCH: tl.constexpr = False):
    r = tl.program_id(0)
    sp = tl.program_id(1)
    h = tl.arange(0, H)
    c = tl.arange(0, 256)
    if PDL:
        _gdc_wait()
    t_lo = sp * TPS
    t_hi = tl.minimum(t_lo + TPS, NT)
    kk = tl.arange(0, BK)
    wrow = widx + r.to(tl.int64) * wi_s0
    erow = eidx + r.to(tl.int64) * ei_s0
    if PREFETCH:
        # Software pipeline, prologue: the first window tile's and the first extra tile's rows, and the next tile's
        # indices of each, go in flight before Q-RoPE, so their latency overlaps the prologue instead of tile 0.
        # Loads past the CTA's tiles are masked off (-1 indices read nothing).
        tw_hi = tl.minimum(t_hi, NWT)
        wkey = t_lo * BK + kk
        w_idx = tl.load(wrow + wkey * wi_s1, mask=(wkey < W) & (t_lo < tw_hi), other=-1)
        w_idx_n = tl.load(wrow + (wkey + BK) * wi_s1, mask=(wkey + BK < W) & (t_lo + 1 < tw_hi), other=-1)
        w_w, w_s = _gather_words(win, w_idx, w_idx >= 0, win_ps, win_rs, WTOK, False, BK)
        if EXT != 0:
            te_lo = tl.maximum(t_lo, NWT)
            ekey = (te_lo - NWT) * BK + kk
            e_idx = tl.load(erow + ekey * ei_s1, mask=(ekey < E) & (te_lo < t_hi), other=-1)
            e_idx_n = tl.load(erow + (ekey + BK) * ei_s1, mask=(ekey + BK < E) & (te_lo + 1 < t_hi), other=-1)
            e_w, e_s = _gather_words(ext, e_idx, e_idx >= 0, ext_ps, ext_rs, ETOK, EXT == 1, BK)

    # ---- Q-RoPE (fp32, rounded to BF16)
    qb = q + r.to(tl.int64) * q_s0 + h[:, None] * q_s1 + 2 * c[None, :]
    x_e = tl.load(qb).to(tl.float32)
    x_o = tl.load(qb + 1).to(tl.float32)
    p_r = tl.load(pos + r)
    cs_row = p_r.to(tl.int64) * cs_s0
    tail = c >= 224
    cs = tl.load(cos_sin + cs_row + (c - 224), mask=tail, other=1.0)[None, :]
    sn = tl.load(cos_sin + cs_row + 32 + (c - 224), mask=tail, other=0.0)[None, :]
    if USE_QR:
        # For H=64, store/reload via workspace so Triton keeps Q in SMEM instead of 64 KB of registers.
        qrow = qr + r.to(tl.int64) * (2 * H * 256) + h[:, None] * 256 + c[None, :]
        tl.store(qrow, (x_e * cs - x_o * sn).to(tl.bfloat16))
        tl.store(qrow + H * 256, (x_e * sn + x_o * cs).to(tl.bfloat16))
        tl.debug_barrier()
        qe = tl.load(qrow)
        qo = tl.load(qrow + H * 256)
    else:
        # For TP4 (H=16) or TP2 (H=32), Q is only 16-32 KB and stays in registers/SMEM with zero global round-trip.
        qe = (x_e * cs - x_o * sn).to(tl.bfloat16)
        qo = (x_e * sn + x_o * cs).to(tl.bfloat16)

    m = tl.full([H], -1.0e30, tl.float32)        # finite floor, as the reference's peak: empty rows give 0, not NaN
    l = tl.zeros([H], tl.float32)
    acc_e = tl.zeros([H, 256], tl.float32)
    acc_o = tl.zeros([H, 256], tl.float32)
    # rows with no valid key at all (CUDA-graph padding rows) skip the key loops and output 0
    wa = tl.arange(0, WP2)
    n_valid = tl.sum((tl.load(wrow + wa * wi_s1, mask=wa < W, other=-1) >= 0).to(tl.int32), 0)
    if EXT != 0:
        ea = tl.arange(0, EP2)
        n_valid += tl.sum((tl.load(erow + ea * ei_s1, mask=ea < E, other=-1) >= 0).to(tl.int32), 0)
    t_hi = tl.where(n_valid > 0, t_hi, t_lo)
    if PREFETCH:
        # Software pipeline, steady state: tile t+1's rows and tile t+2's indices are issued before tile t is
        # dequantized and attended, so one tile of math covers the idx -> gather latency chain that otherwise stalls
        # every tile. Same tiles, same order, same arithmetic as the plain loops: bit-identical output.
        tw_hi = tl.minimum(t_hi, NWT)
        for t in range(t_lo, tw_hi):                                     # window tiles (FP8)
            n_w, n_s = _gather_words(win, w_idx_n, w_idx_n >= 0, win_ps, win_rs, WTOK, False, BK)
            key2 = (t + 2) * BK + kk
            w_idx_nn = tl.load(wrow + key2 * wi_s1, mask=(key2 < W) & (t + 2 < tw_hi), other=-1)
            ke, ko = _dequant_words(w_w, w_s, False, BK)
            m, l, acc_e, acc_o = _attend_tile(qe, qo, ke, ko, w_idx >= 0, m, l, acc_e, acc_o, qk_scale, rt_nz,
                                              H, UNCHAIN)
            w_idx, w_w, w_s, w_idx_n = w_idx_n, n_w, n_s, w_idx_nn
        if EXT != 0:                                                     # extra tiles (1: FP4, 2: FP8)
            for t in range(tl.maximum(t_lo, NWT), t_hi):
                n_w, n_s = _gather_words(ext, e_idx_n, e_idx_n >= 0, ext_ps, ext_rs, ETOK, EXT == 1, BK)
                key2 = (t + 2 - NWT) * BK + kk
                e_idx_nn = tl.load(erow + key2 * ei_s1, mask=(key2 < E) & (t + 2 < t_hi), other=-1)
                ke, ko = _dequant_words(e_w, e_s, EXT == 1, BK)
                m, l, acc_e, acc_o = _attend_tile(qe, qo, ke, ko, e_idx >= 0, m, l, acc_e, acc_o, qk_scale, rt_nz,
                                                  H, UNCHAIN)
                e_idx, e_w, e_s, e_idx_n = e_idx_n, n_w, n_s, e_idx_nn
    else:
        for t in range(t_lo, tl.minimum(t_hi, NWT)):                     # window tiles (FP8)
            key = t * BK + kk
            idx = tl.load(wrow + key * wi_s1, mask=key < W, other=-1)
            valid = idx >= 0
            ke, ko = _load_kv(win, idx, valid, win_ps, win_rs, WTOK, False, WALIGN, BK, VEC32)
            m, l, acc_e, acc_o = _attend_tile(qe, qo, ke, ko, valid, m, l, acc_e, acc_o, qk_scale, rt_nz,
                                              H, UNCHAIN)
        if EXT != 0:                                                     # extra tiles (1: FP4, 2: FP8)
            for t in range(tl.maximum(t_lo, NWT), t_hi):
                key = (t - NWT) * BK + kk
                idx = tl.load(erow + key * ei_s1, mask=key < E, other=-1)
                valid = idx >= 0
                ke, ko = _load_kv(ext, idx, valid, ext_ps, ext_rs, ETOK, EXT == 1, EALIGN, BK, VEC32)
                m, l, acc_e, acc_o = _attend_tile(qe, qo, ke, ko, valid, m, l, acc_e, acc_o, qk_scale, rt_nz,
                                                  H, UNCHAIN)
    if PDL:
        _gdc_launch()

    if SPLIT:
        slot = r.to(tl.int64) * n_split + sp
        pa = part_acc + slot * (2 * H * 256) + h[:, None] * 256 + c[None, :]
        tl.store(pa, acc_e)
        tl.store(pa + H * 256, acc_o)
        tl.store(part_ml + slot * (2 * H) + h, m)
        tl.store(part_ml + slot * (2 * H) + H + h, l)
    else:
        sk = tl.load(sink + h).to(tl.float32) * 1.4426950408889634
        denom = l + tl.exp2(sk - m)
        _finish_store(acc_e, acc_o, denom, out, r, h, c, cs_row, cos_sin, H)


@triton.jit
def _k1_combine(pos, cos_sin, cs_s0, sink, out, part_acc, part_ml, n_split,
                H: tl.constexpr, HB: tl.constexpr, SP2: tl.constexpr, PDL: tl.constexpr):
    """Merge the FP32 split partials of one row (HB heads), add the sink, normalize, BF16, inverse RoPE, store."""
    r = tl.program_id(0)
    hb = tl.program_id(1)
    h = hb * HB + tl.arange(0, HB)
    c = tl.arange(0, 256)
    s = tl.arange(0, SP2)
    if PDL:
        _gdc_wait()
    row = r.to(tl.int64) * n_split
    ml = part_ml + (row + s[:, None]) * (2 * H) + h[None, :]
    smask = (s < n_split)[:, None]
    ms = tl.load(ml, mask=smask, other=float("-inf"))
    ls = tl.load(ml + H, mask=smask, other=0.0)
    mx = tl.max(ms, 0)
    w = tl.exp2(ms - mx[None, :])
    sk = tl.load(sink + h).to(tl.float32) * 1.4426950408889634
    denom = tl.sum(w * ls, 0) + tl.exp2(sk - mx)
    acc_e = tl.zeros([HB, 256], tl.float32)
    acc_o = tl.zeros([HB, 256], tl.float32)
    for i in range(0, n_split):
        wi = tl.exp2(tl.load(part_ml + (row + i) * (2 * H) + h) - mx)[:, None]
        pa = part_acc + (row + i) * (2 * H * 256) + h[:, None] * 256 + c[None, :]
        acc_e += wi * tl.load(pa)
        acc_o += wi * tl.load(pa + H * 256)
    if PDL:
        _gdc_launch()
    p_r = tl.load(pos + r)
    _finish_store(acc_e, acc_o, denom, out, r, h, c, p_r.to(tl.int64) * cs_s0, cos_sin, H)


# ---- host side -----------------------------------------------------------------------------------------------------
NUM_WARPS = 8
COMBINE_HB = 8
UNCHAIN = True
TILE_OVERRIDE = None    # tuning hooks: key tile size, ptxas register cap, split count
MAXNREG = None
SPLIT_OVERRIDE = None
_DEV = {}
_PLAN = {}


def _device_info(device):
    """(SM count, key tile, PDL). 32-key tiles need ~110 KB of shared memory (Q 64 KB + K/V tile 32 KB + P and
    conversion scratch): more than the ~99 KB of consumer parts (sm_86/89/120), which get 16-key tiles."""
    key = device.index if device.index is not None else torch.cuda.current_device()
    if key not in _DEV:
        props = torch.cuda.get_device_properties(key)
        big_smem = (props.major, props.minor) in ((8, 0), (9, 0), (10, 0), (10, 3))
        _DEV[key] = (props.multi_processor_count, 32 if big_smem else 16, _HAS_PDL and props.major >= 9)
    sms, bk, pdl = _DEV[key]
    return sms, (TILE_OVERRIDE or bk), pdl


def _partitions(n_tiles):
    """The distinct (splits, tiles per split) partitions of n_tiles key tiles, fewest tiles per split last."""
    out = []
    for s in range(1, n_tiles + 1):
        tps = -(-n_tiles // s)
        part = (-(-n_tiles // tps), tps)
        if part not in out:
            out.append(part)
    return out


# Plan cost constants in key-tile units, a least-squares fit to H200 timings of every partition of 4, 5 and 20 key tiles
# at 1-256 rows (kar/k1_plan_fit.py fits them and compares the resulting plans with the measured fastest partitions).
CTA_FIXED_TILES = 3.20  # per-CTA prologue and epilogue, per wave
PARTIAL_TILES = 0.0138  # FP32 partial written and read back by the combine, per (row, split)
COMBINE_SPLIT_TILES = 0.139  # the combine's pass over one split's partial of a row


def _plan_cost(rows, s_eff, tps, sms):
    """Cost in tile units: waves x (tiles per CTA + per-CTA fixed work), plus, when split, the FP32 partials and the
    combine's per-split pass (one CTA per SM, so waves = ceil(rows x splits / SMs))."""
    waves = -(-(rows * s_eff) // sms)
    combine = (PARTIAL_TILES * rows + COMBINE_SPLIT_TILES) * s_eff if s_eff > 1 else 0.0
    return waves * (tps + CTA_FIXED_TILES) + combine


def _plan(rows, n_tiles, sms):
    """Key splits per row: the partition of least cost (_plan_cost) for this call's row count."""
    k = (rows, n_tiles, sms)
    if k not in _PLAN:
        best = None
        for s_eff, tps in _partitions(n_tiles):
            cost = _plan_cost(rows, s_eff, tps, sms)
            if best is None or cost < best[0] - 1e-9:
                best = (cost, s_eff, tps)
        _PLAN[k] = best[1:]
    return _PLAN[k]


# Split plan of a call (ARC_K1_PLAN, read at import):
#   "invariant" (default): every call with at most INVARIANT_ROWS query rows (decode, verify and draft calls; the
#       runner sets INVARIANT_ROWS to its largest one) takes the plan of its key tiles alone (_invariant_plan), so its
#       rows' bits do not depend on the call's row count: a DP rank's rows padded to the peers' common decode graph
#       bucket, run eagerly in a mixed step, or alone give the same output. Larger calls (prefill chunks) keep the
#       per-call plan (_plan).
#   "rows": the per-call plan for every call (rows-dependent bits; the previous behaviour).
# The tile count must not depend on the batch either: it comes from the key widths W = win_idx.shape[1] and
# E = ext_idx.shape[1], which are fixed per layer in decode (W = the 128-token window; E = the indexer top-k, since the
# index scores are at least top-k wide, hopper.hopper_paged_index; or the DSpark draft block). A row with fewer valid
# keys pads its indices with -1 and keeps the same tiles.
PLAN_MODE = os.environ.get("ARC_K1_PLAN", "invariant")
if PLAN_MODE not in ("invariant", "rows"):
    raise ValueError(f"ARC_K1_PLAN must be 'invariant' or 'rows', got {PLAN_MODE!r}")
# Set by the runner (set_invariant_rows); ARC_K1_INVARIANT_ROWS overrides it (measurement), 32 without either.
INVARIANT_ROWS = int(os.environ.get("ARC_K1_INVARIANT_ROWS", "0")) or 32
_INVARIANT_ROWS_PINNED = bool(int(os.environ.get("ARC_K1_INVARIANT_ROWS", "0")))
_PLANNED = False  # kernel_fn has planned a call with the current bound


def set_invariant_rows(rows: int) -> None:
    """The runner's largest decode-sized call (max batch x verify rows per sequence). Calls up to it share one plan per
    key-tile count. Set before any K1 call: graphs captured earlier keep the plan they were captured with, so a
    different bound after a call raises (e.g. a second runner with another max batch in the same process)."""
    global INVARIANT_ROWS
    if rows <= 0:
        raise ValueError("invariant rows must be positive")
    if _INVARIANT_ROWS_PINNED or int(rows) == INVARIANT_ROWS:
        return
    if _PLANNED:
        raise RuntimeError(f"K1 already planned calls with INVARIANT_ROWS={INVARIANT_ROWS}; a bound of {rows} now "
                           "would give later calls another partition than earlier ones (and captured graphs)")
    INVARIANT_ROWS = int(rows)


_INVARIANT = {}


def _invariant_plan_for(rows_max, n_tiles, sms):
    """(splits, tiles per split) from the key tiles and the runner's largest decode call alone: the fixed partition
    whose worst relative cost-model regret against each call size's own plan (_plan), over every call size
    1..rows_max, is the smallest. Relative, because a step runs one K1 call per layer whatever its row count, and a
    step with more rows takes longer: an absolute regret at the largest calls would be paid for at the smallest. On the
    H200 timings behind the cost constants this is the measured best partition by worst relative regret for 4, 5 and
    20 tiles at rows_max 32-256, and by worst absolute regret too up to rows_max 64."""
    key = (rows_max, n_tiles, sms)
    if key not in _INVARIANT:
        sizes = range(1, max(rows_max, 1) + 1)
        best = [_plan_cost(rows, *_plan(rows, n_tiles, sms), sms) for rows in sizes]

        def regret(part):
            return max(_plan_cost(rows, *part, sms) / cost - 1.0 for rows, cost in zip(sizes, best, strict=True))

        _INVARIANT[key] = min(_partitions(n_tiles), key=regret)
    return _INVARIANT[key]


def _invariant_plan(n_tiles, sms):
    return _invariant_plan_for(INVARIANT_ROWS, n_tiles, sms)


def _select_plan(rows, n_tiles, sms):
    if SPLIT_OVERRIDE:
        tps = triton.cdiv(n_tiles, SPLIT_OVERRIDE)
        return triton.cdiv(n_tiles, tps), tps
    if PLAN_MODE == "invariant" and rows <= INVARIANT_ROWS:
        return _invariant_plan(n_tiles, sms)
    return _plan(rows, n_tiles, sms)


def _aligned16(cache):
    return cache.data_ptr() % 16 == 0 and cache.stride(0) % 16 == 0 and cache.stride(1) % 16 == 0


def kernel_fn(q, positions, cos_sin, win_cache, win_idx, ext_cache, ext_idx, sink, scale):
    global _PLANNED
    rows = q.shape[0]
    heads = int(q.shape[1]) if q.dim() == 3 else 64
    device = q.device
    out = torch.empty(rows, heads, 512, dtype=torch.bfloat16, device=device)
    if rows == 0:
        return out
    if q.stride(2) != 1:
        q = q.contiguous()
    if cos_sin.dtype != torch.float32 or cos_sin.stride(1) != 1:
        cos_sin = cos_sin.float().contiguous()
    if positions.dtype != torch.int32 or positions.stride(0) != 1:
        positions = positions.int().contiguous()
    if sink.dtype != torch.float32 or sink.stride(0) != 1:
        sink = sink.float().contiguous()
    if win_idx.dtype != torch.int32:
        win_idx = win_idx.int()
    if ext_idx.dtype != torch.int32:
        ext_idx = ext_idx.int()
    if win_cache.stride(3) != 1 or ext_cache.stride(3) != 1:
        raise ValueError("cache rows must be contiguous bytes")
    # Host-side contract checks (cheap: shapes and dtypes only, no device sync).
    if q.dim() != 3 or heads not in (16, 32, 64) or q.shape[2] != 512 or q.dtype != torch.bfloat16:
        raise ValueError(f"q must be BF16 [rows, 16|32|64, 512], got {q.dtype} {tuple(q.shape)}")
    if win_cache.dtype != torch.uint8 or win_cache.dim() != 4 or win_cache.shape[-1] != 528:
        raise ValueError(f"win_cache must be uint8 [pages, tokens, 1, 528], got {win_cache.dtype} {tuple(win_cache.shape)}")
    if ext_cache.dtype != torch.uint8 or ext_cache.dim() != 4 or ext_cache.shape[-1] not in (288, 528):
        raise ValueError(f"ext_cache must be uint8 [pages, tokens, 1, 288 | 528], got {ext_cache.dtype} "
                         f"{tuple(ext_cache.shape)}")
    if win_idx.dim() != 2 or win_idx.shape[0] != rows or ext_idx.dim() != 2 or ext_idx.shape[0] != rows:
        raise ValueError("win_idx and ext_idx must be [rows, width]")
    if positions.numel() != rows or sink.numel() != heads or cos_sin.dim() != 2 or cos_sin.shape[1] != 64:
        raise ValueError(f"positions must have one entry per row, sink {heads} entries, cos_sin [P, 64]")
    W = win_idx.shape[1]
    E = ext_idx.shape[1]
    EXT = 0 if E == 0 else (1 if ext_cache.shape[-1] == 288 else 2)
    sms, BK, pdl = _device_info(device)
    bk_env = int(os.environ.get("RESIN_M_K1_BK", "0") or "0")
    bk_large = int(os.environ.get("RESIN_M_K1_BK_LARGE", "0") or "0")
    bk_large_min = int(os.environ.get("RESIN_M_K1_BK_LARGE_MIN_ROWS", "64") or "64")
    if bk_env in (16, 32, 64):
        BK = bk_env
    elif bk_large in (16, 32, 64) and rows >= bk_large_min:
        BK = bk_large
    nwt = triton.cdiv(W, BK)
    n_tiles = nwt + (triton.cdiv(E, BK) if EXT else 0)
    _PLANNED = True
    split_env = int(os.environ.get("RESIN_M_K1_SPLIT", "0") or "0")
    if split_env > 0:
        tps = triton.cdiv(max(n_tiles, 1), split_env)
        n_split = triton.cdiv(max(n_tiles, 1), tps)
    else:
        n_split, tps = _select_plan(rows, max(n_tiles, 1), sms)
    split = n_split > 1
    use_qr = heads >= 64
    qr = torch.empty(rows, 2, heads, 256, dtype=torch.bfloat16, device=device) if use_qr else q
    if split:
        part_acc = torch.empty(rows * n_split, 2, heads, 256, dtype=torch.float32, device=device)
        part_ml = torch.empty(rows * n_split, 2, heads, dtype=torch.float32, device=device)
    else:
        part_acc = part_ml = qr
    out32 = out.view(torch.int32)
    maxnreg_env = int(os.environ.get("RESIN_M_K1_MAXNREG", "0") or "0")
    maxnreg = maxnreg_env or MAXNREG
    extra = {"maxnreg": maxnreg} if maxnreg else {}
    num_warps = int(os.environ.get("RESIN_M_K1_WARPS", str(NUM_WARPS)))
    num_stages = int(os.environ.get("RESIN_M_K1_STAGES", "1"))
    vec32 = os.environ.get("RESIN_M_K1_VEC32", "0") == "1"
    unchain_env = os.environ.get("RESIN_M_K1_UNCHAIN", "")
    unchain = (unchain_env == "1") if unchain_env in ("0", "1") else (UNCHAIN if heads >= 64 else False)
    walign, ealign = _aligned16(win_cache), _aligned16(ext_cache)
    # The prefetch pipeline gathers whole rows as 128-bit words: 16-byte aligned rows only (else the plain loops).
    prefetch = os.environ.get("RESIN_M_K1_PREFETCH", "0") == "1" and walign and (EXT == 0 or ealign)
    _k1_main[(rows, n_split)](
        q, q.stride(0), q.stride(1), positions, cos_sin, cos_sin.stride(0), qr,
        win_cache, win_cache.stride(0), win_cache.stride(1), win_idx, win_idx.stride(0), win_idx.stride(1), W,
        ext_cache, ext_cache.stride(0), ext_cache.stride(1), ext_idx, ext_idx.stride(0),
        ext_idx.stride(1) if E else 1, E,
        sink, out32, part_acc, part_ml,
        nwt, n_tiles, tps, n_split, float(scale) * LOG2E,
        3,  # rt_nz: any nonzero value Triton does not specialize into a constant (it would for 1)
        H=heads, USE_QR=use_qr,
        WTOK=win_cache.shape[1], ETOK=ext_cache.shape[1], EXT=EXT,
        WP2=max(16, triton.next_power_of_2(W)), EP2=max(16, triton.next_power_of_2(E)),
        WALIGN=walign, EALIGN=ealign,
        SPLIT=split, BK=BK, UNCHAIN=unchain, PDL=pdl, VEC32=vec32, PREFETCH=prefetch,
        num_warps=num_warps, num_stages=num_stages, **extra)
    if split:
        hb = min(COMBINE_HB, heads)
        _k1_combine[(rows, heads // hb)](
            positions, cos_sin, cos_sin.stride(0), sink, out32, part_acc, part_ml, n_split,
            H=heads, HB=hb, SP2=max(2, triton.next_power_of_2(n_split)), PDL=pdl, num_warps=4)
    return out
