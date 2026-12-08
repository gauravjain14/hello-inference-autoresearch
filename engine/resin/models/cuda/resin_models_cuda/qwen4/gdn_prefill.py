"""Varlen Gated DeltaNet prefill kernels with single-pass interior checkpointing.

Provides:
1. ``gdn_varlen_conv_silu``: single-pass packed varlen width-4 depthwise causal convolution + SiLU emitting
   final convolution tails and optional interior checkpoint windows directly without transposes or extended buffers.
2. ``gdn_varlen_recurrent``: single-kernel exact FP32 recurrence for short packed segments (<= 64 tokens),
   optionally emitting exact FP32 interior checkpoints in the same pass.
3. ``gdn_varlen_chunk``: single-pass chunked (BT=64) Gated DeltaNet scan with exact 4x4 block 16x16 triangular
   solve and exact FP32 interior state checkpointing directly from ``_gdn_chunk_fwd_h_ckpt_kernel`` (eliminating
   the 2x FLA scan + .contiguous() gathers/scatters when interior checkpoints are requested).

Controlled by ``RESIN_QWEN4_GDN_PREFILL`` in ``{"reference", "single_pass"}`` (unset: ``"reference"``).
"""

# No postponed annotations: Triton's interpreter reads tl.constexpr from evaluated annotations.
import os
from typing import Any, cast

import torch
from torch import Tensor

try:
    import triton
    import triton.language as tl
except ImportError:  # CPU-only test environments without Triton
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]

MODE_ENV = "RESIN_QWEN4_GDN_PREFILL"
MODES = ("reference", "single_pass")
# Crossover where single-kernel recurrence beats chunked matmul pipeline.
SMALL_PREFILL_MAX_LEN = 64
CHUNK_SIZE = 64
_BV = 32
_QK_L2_EPS = 1e-6

PDL_KERNELS = {
    "_gdn_varlen_conv_silu_kernel": ("weight_ptr",),
    "_gdn_varlen_recurrent_kernel": (),
    "_gdn_chunk_kkt_kernel": (),
    "_gdn_chunk_solve_tril_kernel": (),
    "_gdn_chunk_wu_kernel": (),
    "_gdn_chunk_fwd_h_ckpt_kernel": (),
    "_gdn_chunk_fwd_o_kernel": (),
}


def prefill_mode() -> str:
    """GDN prefill interior-checkpoint backend chosen by RESIN_QWEN4_GDN_PREFILL (unset: 'reference')."""
    mode = os.environ.get(MODE_ENV, "reference")
    if mode not in MODES:
        raise ValueError(f"{MODE_ENV}={mode!r}: expected one of {MODES}")
    return mode


if triton is not None:

    @triton.jit
    def _gdn_varlen_conv_silu_kernel(
        x_ptr,
        state_ptr,
        weight_ptr,
        cu_ptr,
        ckpt_off_ptr,
        ckpt_map_ptr,
        out_ptr,
        tail_ptr,
        ckpt_out_ptr,
        x_stride_t,
        out_stride_t,
        C: tl.constexpr,
        W: tl.constexpr,
        BC: tl.constexpr,
        BT: tl.constexpr,
        HAS_CKPT: tl.constexpr,
        USE_PDL: tl.constexpr,
    ):
        """Single-pass packed varlen width-4 depthwise conv + SiLU + tail + optional interior conv checkpoint."""
        tl.static_assert(W == 4, "Qwen4 GDN uses a width-4 convolution")
        ic = tl.program_id(0)
        it = tl.program_id(1)
        n = tl.program_id(2)

        oc = ic * BC + tl.arange(0, BC)
        c_ok = oc < C
        w0 = tl.load(weight_ptr + oc * 4 + 0, mask=c_ok, other=0.0).to(tl.float32)
        w1 = tl.load(weight_ptr + oc * 4 + 1, mask=c_ok, other=0.0).to(tl.float32)
        w2 = tl.load(weight_ptr + oc * 4 + 2, mask=c_ok, other=0.0).to(tl.float32)
        w3 = tl.load(weight_ptr + oc * 4 + 3, mask=c_ok, other=0.0).to(tl.float32)
        if USE_PDL:
            tl.extra.cuda.gdc_wait()

        start = tl.load(cu_ptr + n)
        end = tl.load(cu_ptr + n + 1)
        seq_len = end - start
        t0 = it * BT
        if t0 >= seq_len:
            if USE_PDL:
                tl.extra.cuda.gdc_launch_dependents()
            return

        state_base = (start * 0 + n) * C * 3 + oc * 3
        s0 = tl.load(state_ptr + state_base + 0, mask=c_ok, other=0.0).to(tl.float32)
        s1 = tl.load(state_ptr + state_base + 1, mask=c_ok, other=0.0).to(tl.float32)
        s2 = tl.load(state_ptr + state_base + 2, mask=c_ok, other=0.0).to(tl.float32)

        # Load the 3 tokens preceding t0 for this tile (from conv_state when < 0, else x).
        t_m3 = t0 - 3
        t_m2 = t0 - 2
        t_m1 = t0 - 1
        x_m3 = tl.where(
            t_m3 < 0,
            tl.where(t_m3 == -3, s0, tl.where(t_m3 == -2, s1, s2)),
            tl.load(x_ptr + (start + tl.maximum(t_m3, 0)) * x_stride_t + oc, mask=c_ok & (t_m3 >= 0), other=0.0).to(tl.float32),
        )
        x_m2 = tl.where(
            t_m2 < 0,
            tl.where(t_m2 == -3, s0, tl.where(t_m2 == -2, s1, s2)),
            tl.load(x_ptr + (start + tl.maximum(t_m2, 0)) * x_stride_t + oc, mask=c_ok & (t_m2 >= 0), other=0.0).to(tl.float32),
        )
        x_m1 = tl.where(
            t_m1 < 0,
            tl.where(t_m1 == -3, s0, tl.where(t_m1 == -2, s1, s2)),
            tl.load(x_ptr + (start + tl.maximum(t_m1, 0)) * x_stride_t + oc, mask=c_ok & (t_m1 >= 0), other=0.0).to(tl.float32),
        )

        # Shift register across BT tokens of this tile (1 x load per token!).
        p0, p1, p2 = x_m3, x_m2, x_m1
        t_end = tl.minimum(t0 + BT, seq_len)
        for t in range(t0, t_end):
            t_abs = start + t
            xt = tl.load(x_ptr + t_abs * x_stride_t + oc, mask=c_ok, other=0.0).to(tl.float32)
            acc = p0 * w0 + p1 * w1 + p2 * w2 + xt * w3
            acc_bf16 = acc.to(out_ptr.dtype.element_ty).to(tl.float32)
            silu_val = acc_bf16 * tl.sigmoid(acc_bf16)
            tl.store(out_ptr + t_abs * out_stride_t + oc, silu_val.to(out_ptr.dtype.element_ty), mask=c_ok)
            p0, p1, p2 = p1, p2, xt

        # Tile 0 also writes the row's final conv tail and optional interior conv checkpoint.
        if it == 0:
            for k_s in tl.static_range(3):
                idx = seq_len - 3 + k_s
                val = tl.where(
                    idx < 0,
                    tl.where(idx == -3, s0, tl.where(idx == -2, s1, s2)),
                    tl.load(
                        x_ptr + (start + tl.maximum(idx, 0)) * x_stride_t + oc,
                        mask=c_ok & (idx >= 0),
                        other=0.0,
                    ).to(tl.float32),
                )
                tl.store(tail_ptr + state_base + k_s, val.to(tail_ptr.dtype.element_ty), mask=c_ok)

            if HAS_CKPT:
                c_off = tl.load(ckpt_off_ptr + n)
                if c_off > 0:
                    c_idx = tl.load(ckpt_map_ptr + n)
                    c_base = c_idx * C * 3 + oc * 3
                    for k_s in tl.static_range(3):
                        idx = c_off - 3 + k_s
                        val = tl.where(
                            idx < 0,
                            tl.where(idx == -3, s0, tl.where(idx == -2, s1, s2)),
                            tl.load(
                                x_ptr + (start + tl.maximum(idx, 0)) * x_stride_t + oc,
                                mask=c_ok & (idx >= 0),
                                other=0.0,
                            ).to(tl.float32),
                        )
                        tl.store(ckpt_out_ptr + c_base + k_s, val.to(ckpt_out_ptr.dtype.element_ty), mask=c_ok)
        if USE_PDL:
            tl.extra.cuda.gdc_launch_dependents()

    @triton.jit
    def _gdn_varlen_recurrent_kernel(
        q_ptr,
        k_ptr,
        v_ptr,
        g_ptr,
        beta_ptr,
        h0_ptr,
        out_ptr,
        ht_ptr,
        cu_ptr,
        ckpt_off_ptr,
        ckpt_map_ptr,
        ckpt_out_ptr,
        q_stride_t,
        k_stride_t,
        v_stride_t,
        g_stride_t,
        beta_stride_t,
        out_stride_t,
        scale,
        HK: tl.constexpr,
        HV: tl.constexpr,
        K: tl.constexpr,
        V: tl.constexpr,
        BV: tl.constexpr,
        HAS_CKPT: tl.constexpr,
        USE_PDL: tl.constexpr,
    ):
        if USE_PDL:
            tl.extra.cuda.gdc_wait()
        n = tl.program_id(0)
        vh = tl.program_id(1)
        iv = tl.program_id(2)
        kh = vh // (HV // HK)

        start = tl.load(cu_ptr + n)
        end = tl.load(cu_ptr + n + 1)
        ckpt_t = start * 0 - 1
        ckpt_idx = start * 0
        if HAS_CKPT:
            c_off = tl.load(ckpt_off_ptr + n)
            if c_off > 0:
                ckpt_t = start + c_off - 1
                ckpt_idx = tl.load(ckpt_map_ptr + n)

        ok = tl.arange(0, K)
        ov = iv * BV + tl.arange(0, BV)
        zero64 = start * 0
        state_base = (zero64 + n * HV + vh) * K * V
        tile = ok[:, None] * V + ov[None, :]
        h = tl.load(h0_ptr + state_base + tile).to(tl.float32)

        for t in range(start, end):
            t64 = zero64 + t
            q_t = tl.load(q_ptr + t64 * q_stride_t + kh * K + ok).to(tl.float32)
            k_t = tl.load(k_ptr + t64 * k_stride_t + kh * K + ok).to(tl.float32)
            v_t = tl.load(v_ptr + t64 * v_stride_t + vh * V + ov).to(tl.float32)
            g_t = tl.load(g_ptr + t64 * g_stride_t + vh).to(tl.float32)
            b_t = tl.load(beta_ptr + t64 * beta_stride_t + vh).to(tl.float32)

            q_t = q_t / tl.sqrt(tl.sum(q_t * q_t) + 1e-6) * scale
            k_t = k_t / tl.sqrt(tl.sum(k_t * k_t) + 1e-6)

            h = h * tl.exp(g_t)
            v_pred = tl.sum(h * k_t[:, None], axis=0)
            delta = (v_t - v_pred) * b_t
            h = h + k_t[:, None] * delta[None, :]
            o_t = tl.sum(h * q_t[:, None], axis=0)
            tl.store(out_ptr + t64 * out_stride_t + vh * V + ov, o_t.to(out_ptr.dtype.element_ty))
            if HAS_CKPT:
                if t == ckpt_t:
                    c_base = (ckpt_idx * HV + vh) * K * V
                    tl.store(ckpt_out_ptr + c_base + tile, h)

        if USE_PDL:
            tl.extra.cuda.gdc_launch_dependents()
        tl.store(ht_ptr + state_base + tile, h)

    @triton.jit
    def _invert_tril_16(A_strict):
        """Exact forward-substitution inverse of (I + A_strict) for a 16x16 strictly lower-triangular block."""
        r = tl.arange(0, 16)
        eye = (r[:, None] == r[None, :]).to(tl.float32)
        inv = eye - A_strict
        # Forward substitution row by row (15 tiny [16] ops, zero overflow for any A_strict).
        for i in tl.static_range(1, 16):
            row_a = tl.sum(tl.where(r[:, None] == i, A_strict, 0.0), axis=0)  # [16]
            # Contribution from j < i: -sum_j A[i, j] * inv[j, :]
            upd = -tl.sum(row_a[:, None] * inv, axis=0)
            upd = tl.where(r < i, upd, tl.where(r == i, 1.0, 0.0))
            inv = tl.where(r[:, None] == i, upd[None, :], inv)
        return inv

    @triton.jit
    def _gdn_chunk_kkt_kernel(
        k_ptr,
        g_ptr,
        beta_ptr,
        cu_ptr,
        chunk_seq_ptr,
        chunk_loc_ptr,
        g_cum_ptr,
        a_ptr,
        k_stride_t,
        g_stride_t,
        beta_stride_t,
        HK: tl.constexpr,
        HV: tl.constexpr,
        K: tl.constexpr,
        BT: tl.constexpr,
        USE_PDL: tl.constexpr,
    ):
        """Local g cumsum + single TF32-TC strictly-lower (k*beta @ k^T) * exp(g_i - g_j) per 64-token chunk."""
        tl.static_assert(BT == 64, "chunked GDN uses BT=64")
        if USE_PDL:
            tl.extra.cuda.gdc_wait()
        c = tl.program_id(0)
        hv = tl.program_id(1)
        hk = hv // (HV // HK)

        n = tl.load(chunk_seq_ptr + c)
        loc = tl.load(chunk_loc_ptr + c)
        bos = tl.load(cu_ptr + n)
        eos = tl.load(cu_ptr + n + 1)
        t0 = bos + loc * BT
        L_c = tl.minimum(BT, eos - t0)

        ot = tl.arange(0, BT)
        t_ok = ot < L_c
        t_abs = (t0 + ot).to(tl.int64)
        ok = tl.arange(0, K)

        g_raw = tl.load(g_ptr + t_abs * g_stride_t + hv, mask=t_ok, other=0.0).to(tl.float32)
        g_cum = tl.cumsum(g_raw, axis=0)
        tl.store(g_cum_ptr + t_abs * HV + hv, g_cum, mask=t_ok)

        b_raw = tl.load(beta_ptr + t_abs * beta_stride_t + hv, mask=t_ok, other=0.0).to(tl.float32)
        k_raw = tl.load(k_ptr + t_abs[:, None] * k_stride_t + hk * K + ok[None, :], mask=t_ok[:, None], other=0.0).to(
            tl.float32
        )
        k_norm = tl.where(t_ok[:, None], k_raw / tl.sqrt(tl.sum(k_raw * k_raw, axis=1)[:, None] + 1e-6), 0.0)
        kb = k_norm * b_raw[:, None]

        strict = ot[:, None] > ot[None, :]
        dots = tl.dot(kb, tl.trans(k_norm), input_precision="tf32")
        a_mat = tl.where(strict, dots * tl.exp(tl.where(strict, g_cum[:, None] - g_cum[None, :], 0.0)), 0.0)

        a_base = (c.to(tl.int64) * HV + hv) * (BT * BT)
        if USE_PDL:
            tl.extra.cuda.gdc_launch_dependents()
        tl.store(a_ptr + a_base + ot[:, None] * BT + ot[None, :], a_mat)

    @triton.jit
    def _gdn_chunk_solve_tril_kernel(
        a_ptr,
        a_inv_ptr,
        HV: tl.constexpr,
        BT: tl.constexpr,
        USE_PDL: tl.constexpr,
    ):
        """Exact 4x4 block-16x16 forward-substitution + Schur-complement inverse of (I + A) -> BF16 A_inv."""
        tl.static_assert(BT == 64, "chunked GDN uses BT=64")
        if USE_PDL:
            tl.extra.cuda.gdc_wait()
        c = tl.program_id(0)
        hv = tl.program_id(1)
        base = (c.to(tl.int64) * HV + hv) * (BT * BT)
        r = tl.arange(0, 16)
        r0 = r[:, None] * BT + r[None, :]

        A00 = tl.load(a_ptr + base + r0)
        A11 = tl.load(a_ptr + base + (r[:, None] + 16) * BT + (r[None, :] + 16))
        A22 = tl.load(a_ptr + base + (r[:, None] + 32) * BT + (r[None, :] + 32))
        A33 = tl.load(a_ptr + base + (r[:, None] + 48) * BT + (r[None, :] + 48))

        Ai00 = _invert_tril_16(A00)
        Ai11 = _invert_tril_16(A11)
        Ai22 = _invert_tril_16(A22)
        Ai33 = _invert_tril_16(A33)

        A10 = tl.load(a_ptr + base + (r[:, None] + 16) * BT + r[None, :])
        A20 = tl.load(a_ptr + base + (r[:, None] + 32) * BT + r[None, :])
        A21 = tl.load(a_ptr + base + (r[:, None] + 32) * BT + (r[None, :] + 16))
        A30 = tl.load(a_ptr + base + (r[:, None] + 48) * BT + r[None, :])
        A31 = tl.load(a_ptr + base + (r[:, None] + 48) * BT + (r[None, :] + 16))
        A32 = tl.load(a_ptr + base + (r[:, None] + 48) * BT + (r[None, :] + 32))

        Ai10 = -tl.dot(Ai11, tl.dot(A10, Ai00, input_precision="ieee"), input_precision="ieee")
        Ai21 = -tl.dot(Ai22, tl.dot(A21, Ai11, input_precision="ieee"), input_precision="ieee")
        Ai32 = -tl.dot(Ai33, tl.dot(A32, Ai22, input_precision="ieee"), input_precision="ieee")
        Ai20 = -tl.dot(
            Ai22,
            tl.dot(A20, Ai00, input_precision="ieee") + tl.dot(A21, Ai10, input_precision="ieee"),
            input_precision="ieee",
        )
        Ai31 = -tl.dot(
            Ai33,
            tl.dot(A31, Ai11, input_precision="ieee") + tl.dot(A32, Ai21, input_precision="ieee"),
            input_precision="ieee",
        )
        Ai30 = -tl.dot(
            Ai33,
            tl.dot(A30, Ai00, input_precision="ieee")
            + tl.dot(A31, Ai10, input_precision="ieee")
            + tl.dot(A32, Ai20, input_precision="ieee"),
            input_precision="ieee",
        )

        out_ty = a_inv_ptr.dtype.element_ty
        z16 = tl.zeros([16, 16], dtype=out_ty)
        tl.store(a_inv_ptr + base + r0, Ai00.to(out_ty))
        tl.store(a_inv_ptr + base + (r[:, None] + 16) * BT + (r[None, :] + 16), Ai11.to(out_ty))
        tl.store(a_inv_ptr + base + (r[:, None] + 32) * BT + (r[None, :] + 32), Ai22.to(out_ty))
        tl.store(a_inv_ptr + base + (r[:, None] + 48) * BT + (r[None, :] + 48), Ai33.to(out_ty))
        tl.store(a_inv_ptr + base + (r[:, None] + 16) * BT + r[None, :], Ai10.to(out_ty))
        tl.store(a_inv_ptr + base + (r[:, None] + 32) * BT + r[None, :], Ai20.to(out_ty))
        tl.store(a_inv_ptr + base + (r[:, None] + 32) * BT + (r[None, :] + 16), Ai21.to(out_ty))
        tl.store(a_inv_ptr + base + (r[:, None] + 48) * BT + r[None, :], Ai30.to(out_ty))
        tl.store(a_inv_ptr + base + (r[:, None] + 48) * BT + (r[None, :] + 16), Ai31.to(out_ty))
        tl.store(a_inv_ptr + base + (r[:, None] + 48) * BT + (r[None, :] + 32), Ai32.to(out_ty))
        # Zero upper-triangular 16x16 blocks so a_inv needs no torch.zeros.
        tl.store(a_inv_ptr + base + r[:, None] * BT + (r[None, :] + 16), z16)
        tl.store(a_inv_ptr + base + r[:, None] * BT + (r[None, :] + 32), z16)
        tl.store(a_inv_ptr + base + r[:, None] * BT + (r[None, :] + 48), z16)
        tl.store(a_inv_ptr + base + (r[:, None] + 16) * BT + (r[None, :] + 32), z16)
        tl.store(a_inv_ptr + base + (r[:, None] + 16) * BT + (r[None, :] + 48), z16)
        if USE_PDL:
            tl.extra.cuda.gdc_launch_dependents()
        tl.store(a_inv_ptr + base + (r[:, None] + 32) * BT + (r[None, :] + 48), z16)

    @triton.jit
    def _gdn_chunk_wu_kernel(
        a_inv_ptr,
        k_ptr,
        v_ptr,
        g_cum_ptr,
        beta_ptr,
        cu_ptr,
        chunk_seq_ptr,
        chunk_loc_ptr,
        w_ptr,
        u_ptr,
        k_stride_t,
        v_stride_t,
        beta_stride_t,
        HK: tl.constexpr,
        HV: tl.constexpr,
        K: tl.constexpr,
        V: tl.constexpr,
        BT: tl.constexpr,
        USE_PDL: tl.constexpr,
    ):
        """Tensor-core w = A_inv @ (k * beta * exp(g_cum)) and u = A_inv @ (v * beta) per chunk."""
        if USE_PDL:
            tl.extra.cuda.gdc_wait()
        c = tl.program_id(0)
        hv = tl.program_id(1)
        hk = hv // (HV // HK)

        n = tl.load(chunk_seq_ptr + c)
        loc = tl.load(chunk_loc_ptr + c)
        bos = tl.load(cu_ptr + n)
        eos = tl.load(cu_ptr + n + 1)
        t0 = bos + loc * BT
        L_c = tl.minimum(BT, eos - t0)

        ot = tl.arange(0, BT)
        t_ok = ot < L_c
        t_abs = (t0 + ot).to(tl.int64)
        ok = tl.arange(0, K)
        ov = tl.arange(0, V)

        a_base = (c.to(tl.int64) * HV + hv) * (BT * BT)
        a_inv = tl.load(a_inv_ptr + a_base + ot[:, None] * BT + ot[None, :])
        b_raw = tl.load(beta_ptr + t_abs * beta_stride_t + hv, mask=t_ok, other=0.0).to(tl.float32)
        g_cum = tl.load(g_cum_ptr + t_abs * HV + hv, mask=t_ok, other=0.0)

        k_raw = tl.load(k_ptr + t_abs[:, None] * k_stride_t + hk * K + ok[None, :], mask=t_ok[:, None], other=0.0).to(
            tl.float32
        )
        k_norm = tl.where(t_ok[:, None], k_raw / tl.sqrt(tl.sum(k_raw * k_raw, axis=1)[:, None] + 1e-6), 0.0)
        wk = (k_norm * (b_raw * tl.exp(g_cum))[:, None]).to(a_inv.dtype)
        w_out = tl.dot(a_inv, wk, out_dtype=tl.float32)
        tl.store(w_ptr + (t_abs * HV + hv)[:, None] * K + ok[None, :], w_out.to(w_ptr.dtype.element_ty), mask=t_ok[:, None])

        v_raw = tl.load(v_ptr + t_abs[:, None] * v_stride_t + hv * V + ov[None, :], mask=t_ok[:, None], other=0.0).to(
            tl.float32
        )
        vb = (v_raw * b_raw[:, None]).to(a_inv.dtype)
        u_out = tl.dot(a_inv, vb, out_dtype=tl.float32)
        if USE_PDL:
            tl.extra.cuda.gdc_launch_dependents()
        tl.store(u_ptr + (t_abs * HV + hv)[:, None] * V + ov[None, :], u_out.to(u_ptr.dtype.element_ty), mask=t_ok[:, None])

    @triton.jit
    def _gdn_chunk_fwd_h_ckpt_kernel(
        k_ptr,
        w_ptr,
        u_ptr,
        g_cum_ptr,
        h0_ptr,
        h_ptr,
        v_new_ptr,
        ht_ptr,
        cu_ptr,
        chunk_off_ptr,
        ckpt_chunk_ptr,
        ckpt_map_ptr,
        ckpt_out_ptr,
        k_stride_t,
        HK: tl.constexpr,
        HV: tl.constexpr,
        K: tl.constexpr,
        V: tl.constexpr,
        BT: tl.constexpr,
        BV: tl.constexpr,
        HAS_CKPT: tl.constexpr,
        USE_PDL: tl.constexpr,
    ):
        """Sequential inter-chunk FP32 state scan emitting BF16 chunk states, FP32 final state, and exact FP32 interior checkpoints."""
        if USE_PDL:
            tl.extra.cuda.gdc_wait()
        iv = tl.program_id(0)
        nh = tl.program_id(1)
        n = nh // HV
        hv = nh % HV
        hk = hv // (HV // HK)

        bos = tl.load(cu_ptr + n)
        eos = tl.load(cu_ptr + n + 1)
        c_base = tl.load(chunk_off_ptr + n)
        nt = (eos - bos + BT - 1) // BT

        ckpt_chunk = tl.load(ckpt_chunk_ptr + n) if HAS_CKPT else -1
        ckpt_idx = tl.load(ckpt_map_ptr + n) if HAS_CKPT else 0

        ok = tl.arange(0, K)
        ov = iv * BV + tl.arange(0, BV)
        ot = tl.arange(0, BT)
        tile = ok[:, None] * V + ov[None, :]
        state_base = (n * HV + hv).to(tl.int64) * K * V
        b_h = tl.load(h0_ptr + state_base + tile).to(tl.float32)

        for i_t in range(0, nt):
            if HAS_CKPT:
                if i_t == ckpt_chunk:
                    ck_base = (ckpt_idx * HV + hv).to(tl.int64) * K * V
                    tl.store(ckpt_out_ptr + ck_base + tile, b_h)

            c_global = (c_base + i_t).to(tl.int64)
            h_slot = (c_global * HV + hv) * K * V
            b_h_bf16 = b_h.to(h_ptr.dtype.element_ty)
            tl.store(h_ptr + h_slot + tile, b_h_bf16)

            t0 = bos + i_t * BT
            L_c = tl.minimum(BT, eos - t0)
            t_ok = ot < L_c
            t_abs = (t0 + ot).to(tl.int64)

            b_w = tl.load(w_ptr + (t_abs * HV + hv)[:, None] * K + ok[None, :], mask=t_ok[:, None], other=0.0)
            b_u = tl.load(u_ptr + (t_abs * HV + hv)[:, None] * V + ov[None, :], mask=t_ok[:, None], other=0.0).to(
                tl.float32
            )
            b_v_new = b_u - tl.dot(b_w, b_h_bf16, out_dtype=tl.float32)
            tl.store(
                v_new_ptr + (t_abs * HV + hv)[:, None] * V + ov[None, :],
                b_v_new.to(v_new_ptr.dtype.element_ty),
                mask=t_ok[:, None],
            )

            g_c = tl.load(g_cum_ptr + t_abs * HV + hv, mask=t_ok, other=0.0)
            g_last = tl.load(g_cum_ptr + (t0 + L_c - 1).to(tl.int64) * HV + hv)
            b_v_dec = tl.where(t_ok[:, None], b_v_new * tl.exp(g_last - g_c)[:, None], 0.0).to(h_ptr.dtype.element_ty)

            k_raw = tl.load(
                k_ptr + t_abs[:, None] * k_stride_t + hk * K + ok[None, :], mask=t_ok[:, None], other=0.0
            ).to(tl.float32)
            k_norm = tl.where(t_ok[:, None], k_raw / tl.sqrt(tl.sum(k_raw * k_raw, axis=1)[:, None] + 1e-6), 0.0).to(
                h_ptr.dtype.element_ty
            )
            b_h = b_h * tl.exp(g_last) + tl.dot(tl.trans(k_norm), b_v_dec, out_dtype=tl.float32)

        if USE_PDL:
            tl.extra.cuda.gdc_launch_dependents()
        tl.store(ht_ptr + state_base + tile, b_h)

    @triton.jit
    def _gdn_chunk_fwd_o_kernel(
        q_ptr,
        k_ptr,
        v_new_ptr,
        h_ptr,
        g_cum_ptr,
        out_ptr,
        cu_ptr,
        chunk_seq_ptr,
        chunk_loc_ptr,
        q_stride_t,
        k_stride_t,
        out_stride_t,
        scale,
        HK: tl.constexpr,
        HV: tl.constexpr,
        K: tl.constexpr,
        V: tl.constexpr,
        BT: tl.constexpr,
        BV: tl.constexpr,
        USE_PDL: tl.constexpr,
    ):
        """Chunked output projection: inter-chunk (q * exp(g)) @ h + causal intra-chunk ((q @ k^T) * exp(g_i - g_j)) @ v_new."""
        if USE_PDL:
            tl.extra.cuda.gdc_wait()
        iv = tl.program_id(0)
        c = tl.program_id(1)
        hv = tl.program_id(2)
        hk = hv // (HV // HK)

        n = tl.load(chunk_seq_ptr + c)
        loc = tl.load(chunk_loc_ptr + c)
        bos = tl.load(cu_ptr + n)
        eos = tl.load(cu_ptr + n + 1)
        t0 = bos + loc * BT
        L_c = tl.minimum(BT, eos - t0)

        ot = tl.arange(0, BT)
        t_ok = ot < L_c
        t_abs = (t0 + ot).to(tl.int64)
        ok = tl.arange(0, K)
        ov = iv * BV + tl.arange(0, BV)

        q_raw = tl.load(q_ptr + t_abs[:, None] * q_stride_t + hk * K + ok[None, :], mask=t_ok[:, None], other=0.0).to(
            tl.float32
        )
        k_raw = tl.load(k_ptr + t_abs[:, None] * k_stride_t + hk * K + ok[None, :], mask=t_ok[:, None], other=0.0).to(
            tl.float32
        )
        q_norm = tl.where(t_ok[:, None], q_raw / tl.sqrt(tl.sum(q_raw * q_raw, axis=1)[:, None] + 1e-6), 0.0)
        k_norm = tl.where(t_ok[:, None], k_raw / tl.sqrt(tl.sum(k_raw * k_raw, axis=1)[:, None] + 1e-6), 0.0)

        g_c = tl.load(g_cum_ptr + t_abs * HV + hv, mask=t_ok, other=0.0)
        q_bf16 = q_norm.to(h_ptr.dtype.element_ty)
        k_bf16 = k_norm.to(h_ptr.dtype.element_ty)

        h_slot = (c.to(tl.int64) * HV + hv) * K * V
        b_h = tl.load(h_ptr + h_slot + ok[:, None] * V + ov[None, :])
        b_v = tl.load(v_new_ptr + (t_abs * HV + hv)[:, None] * V + ov[None, :], mask=t_ok[:, None], other=0.0)

        inter = tl.dot(q_bf16, b_h, out_dtype=tl.float32) * (tl.exp(g_c) * scale)[:, None]
        qk = tl.dot(q_bf16, tl.trans(k_bf16), out_dtype=tl.float32) * scale
        causal = ot[:, None] >= ot[None, :]
        attn = tl.where(causal, qk * tl.exp(tl.where(causal, g_c[:, None] - g_c[None, :], 0.0)), 0.0)
        intra = tl.dot(attn.to(b_v.dtype), b_v, out_dtype=tl.float32)
        out = (inter + intra).to(out_ptr.dtype.element_ty)
        if USE_PDL:
            tl.extra.cuda.gdc_launch_dependents()
        tl.store(out_ptr + t_abs[:, None] * out_stride_t + hv * V + ov[None, :], out, mask=t_ok[:, None])


def gdn_varlen_conv_silu(
    x: Tensor,
    conv_state: Tensor,
    weight: Tensor,
    cu_seqlens: Tensor,
    max_row_len: int,
    *,
    ckpt_offsets: Tensor | None = None,
    ckpt_map: Tensor | None = None,
    ckpt_count: int = 0,
    pdl: bool = False,
) -> tuple[Tensor, Tensor, Tensor | None]:
    """Single-pass packed varlen width-4 depthwise conv + SiLU, returning (mixed [1, T, C], tail [N, C, 3], ckpt | None)."""
    batch, tokens, channels = x.shape
    if batch != 1 or weight.shape[-1] != 4:
        raise ValueError(f"gdn_varlen_conv_silu expects [1, T, C] and width-4 weight, got {x.shape}, {weight.shape}")
    rows = cu_seqlens.numel() - 1
    has_ckpt = ckpt_offsets is not None and ckpt_count > 0
    if not x.is_cuda and os.environ.get("TRITON_INTERPRET") != "1":
        out = torch.empty_like(x)
        tail = torch.empty_like(conv_state)
        ckpt_out = (
            torch.empty((ckpt_count, channels, 3), dtype=conv_state.dtype, device=x.device) if has_ckpt else None
        )
        w = weight.reshape(channels, 1, 4)
        ends = cu_seqlens.tolist()
        c_offs = ckpt_offsets.tolist() if has_ckpt else [-1] * rows
        c_maps = ckpt_map.tolist() if has_ckpt and ckpt_map is not None else [0] * rows
        for r in range(rows):
            seg = x[0, ends[r] : ends[r + 1]].transpose(0, 1).unsqueeze(0)  # [1, C, L]
            ext = torch.cat([conv_state[r : r + 1], seg], dim=2)  # [1, C, 3 + L]
            conv = torch.nn.functional.conv1d(ext, w, groups=channels)
            out[0, ends[r] : ends[r + 1]] = torch.nn.functional.silu(conv).squeeze(0).transpose(0, 1)
            tail[r] = ext[0, :, -3:]
            if has_ckpt and c_offs[r] > 0:
                assert ckpt_out is not None
                ckpt_out[c_maps[r]] = ext[0, :, c_offs[r] : c_offs[r] + 3]
        return out, tail, ckpt_out

    x_c = x.contiguous()
    s_c = conv_state.contiguous()
    w_c = weight.reshape(channels, 4).contiguous()
    cu = cu_seqlens.to(dtype=torch.int64, device=x.device).contiguous()
    out = torch.empty_like(x_c)
    tail = torch.empty_like(s_c)
    ckpt_out = (
        torch.empty((ckpt_count, channels, 3), dtype=s_c.dtype, device=x.device) if has_ckpt else None
    )
    bc, bt = 64, 64
    dummy = cu
    use_pdl = pdl and x.is_cuda
    launch = {"launch_pdl": True} if use_pdl else {}
    cast(Any, _gdn_varlen_conv_silu_kernel)[(triton.cdiv(channels, bc), triton.cdiv(max_row_len, bt), rows)](
        x_c,
        s_c,
        w_c,
        cu,
        ckpt_offsets if has_ckpt else dummy,
        ckpt_map if has_ckpt else dummy,
        out,
        tail,
        ckpt_out if has_ckpt else tail,
        x_c.stride(1),
        out.stride(1),
        C=channels,
        W=4,
        BC=bc,
        BT=bt,
        HAS_CKPT=has_ckpt,
        USE_PDL=use_pdl,
        num_warps=4,
        **launch,
    )
    return out, tail, ckpt_out


def gdn_varlen_recurrent_reference(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    decay: Tensor,
    beta: Tensor,
    initial_state: Tensor,
    cu_seqlens: Tensor,
    *,
    ckpt_offsets: Tensor | None = None,
    ckpt_map: Tensor | None = None,
    ckpt_count: int = 0,
    pdl: bool = False,
):
    """Exact FP32 PyTorch reference for CPU testing and numerical verification."""
    _, tokens, num_k_heads, key_dim = query.shape
    num_v_heads, value_dim = value.shape[2], value.shape[3]
    head_ratio = num_v_heads // num_k_heads
    scale = key_dim**-0.5
    rows = cu_seqlens.numel() - 1
    out = torch.empty((1, tokens, num_v_heads, value_dim), dtype=value.dtype, device=value.device)
    final_state = torch.empty_like(initial_state, dtype=torch.float32)
    has_ckpt = ckpt_offsets is not None and ckpt_count > 0
    ckpt_state = (
        torch.empty((ckpt_count, num_v_heads, key_dim, value_dim), dtype=torch.float32, device=value.device)
        if has_ckpt
        else None
    )
    q = query[0].float()
    k = key[0].float()
    v = value[0].float()
    g = decay[0].float()
    b = beta[0].float()
    ends = cu_seqlens.tolist()
    c_offs = ckpt_offsets.tolist() if has_ckpt else [-1] * rows
    c_maps = ckpt_map.tolist() if has_ckpt and ckpt_map is not None else [0] * rows
    for row in range(rows):
        h = initial_state[row].float().clone()
        ckpt_t = ends[row] + c_offs[row] - 1 if c_offs[row] > 0 else -1
        for t in range(ends[row], ends[row + 1]):
            qt = q[t]
            kt = k[t]
            qt = qt / torch.sqrt((qt * qt).sum(dim=-1, keepdim=True) + _QK_L2_EPS) * scale
            kt = kt / torch.sqrt((kt * kt).sum(dim=-1, keepdim=True) + _QK_L2_EPS)
            if head_ratio > 1:
                qt = qt.repeat_interleave(head_ratio, dim=0)
                kt = kt.repeat_interleave(head_ratio, dim=0)
            h = h * torch.exp(g[t])[:, None, None]
            v_pred = (h * kt[:, :, None]).sum(dim=1)
            delta = (v[t] - v_pred) * b[t][:, None]
            h = h + kt[:, :, None] * delta[:, None, :]
            out[0, t] = (h * qt[:, :, None]).sum(dim=1).to(value.dtype)
            if has_ckpt and t == ckpt_t:
                assert ckpt_state is not None
                ckpt_state[c_maps[row]] = h
        final_state[row] = h
    if has_ckpt:
        return out, final_state, ckpt_state
    return out, final_state


def gdn_varlen_recurrent(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    decay: Tensor,
    beta: Tensor,
    initial_state: Tensor,
    cu_seqlens: Tensor,
    *,
    ckpt_offsets: Tensor | None = None,
    ckpt_map: Tensor | None = None,
    ckpt_count: int = 0,
    pdl: bool = False,
):
    """Packed varlen Gated DeltaNet scan: returns ``(output, final_state)`` or ``(output, final_state, ckpt_state)``."""
    has_ckpt = ckpt_offsets is not None and ckpt_count > 0
    if not query.is_cuda and os.environ.get("TRITON_INTERPRET") != "1":
        return gdn_varlen_recurrent_reference(
            query,
            key,
            value,
            decay,
            beta,
            initial_state,
            cu_seqlens,
            ckpt_offsets=ckpt_offsets,
            ckpt_map=ckpt_map,
            ckpt_count=ckpt_count,
        )
    batch, tokens, num_k_heads, key_dim = query.shape
    num_v_heads, value_dim = value.shape[2], value.shape[3]
    if batch != 1 or value.shape[:2] != (1, tokens) or key.shape != query.shape:
        raise ValueError("gdn_varlen_recurrent expects packed [1, T, H, D] inputs")
    if num_v_heads % num_k_heads or value_dim % _BV or (key_dim & (key_dim - 1)):
        raise ValueError(
            f"unsupported GDN geometry Hk={num_k_heads} Hv={num_v_heads} K={key_dim} V={value_dim}"
        )
    q = query.contiguous()
    k = key.contiguous()
    v = value.contiguous()
    g = decay.contiguous()
    b = beta.contiguous()
    h0 = initial_state.contiguous()
    cu = cu_seqlens.to(dtype=torch.int64, device=q.device).contiguous()
    rows = cu.numel() - 1
    out = torch.empty_like(v)
    ht = torch.empty((rows, num_v_heads, key_dim, value_dim), dtype=torch.float32, device=q.device)
    ckpt_out = (
        torch.empty((ckpt_count, num_v_heads, key_dim, value_dim), dtype=torch.float32, device=q.device)
        if has_ckpt
        else None
    )
    grid = (rows, num_v_heads, value_dim // _BV)
    use_pdl = pdl and q.is_cuda
    launch = {"launch_pdl": True} if use_pdl else {}
    cast(Any, _gdn_varlen_recurrent_kernel)[grid](
        q,
        k,
        v,
        g,
        b,
        h0,
        out,
        ht,
        cu,
        ckpt_offsets if has_ckpt else cu,
        ckpt_map if has_ckpt else cu,
        ckpt_out if has_ckpt else ht,
        q.stride(1),
        k.stride(1),
        v.stride(1),
        g.stride(1),
        b.stride(1),
        out.stride(1),
        key_dim**-0.5,
        HK=num_k_heads,
        HV=num_v_heads,
        K=key_dim,
        V=value_dim,
        BV=_BV,
        HAS_CKPT=has_ckpt,
        USE_PDL=use_pdl,
        num_warps=4,
        **launch,
    )
    if has_ckpt:
        return out, ht, ckpt_out
    return out, ht


def gdn_varlen_chunk(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    decay: Tensor,
    beta: Tensor,
    initial_state: Tensor,
    cu_seqlens: Tensor,
    row_lengths: tuple[int, ...],
    *,
    ckpt_entries: tuple[tuple[int, int], ...] = (),
    pdl: bool = False,
) -> tuple[Tensor, Tensor, Tensor | None]:
    """Single-pass chunked (BT=64) Gated DeltaNet scan emitting exact FP32 interior checkpoints.

    ``ckpt_entries`` is ``((row, local_offset), ...)`` in destination order. When every ``local_offset`` is a
    multiple of ``CHUNK_SIZE`` (64, always true in serving since ``STATE_BLOCK_TOKENS`` is a multiple of 128),
    checkpoints are emitted directly in FP32 from ``_gdn_chunk_fwd_h_ckpt_kernel`` with zero extra passes.
    For any unaligned ``local_offset % 64 != 0``, the floor-64 FP32 state is advanced by the remaining <64 tokens
    via ``gdn_varlen_recurrent`` without re-scanning or copying the full sequence.
    """
    rows = len(row_lengths)
    ckpt_count = len(ckpt_entries)
    device = query.device
    seen_rows: set[int] = set()
    for r, off in ckpt_entries:
        if not 0 <= r < rows:
            raise ValueError(f"gdn_varlen_chunk checkpoint row {r} out of range 0..{rows - 1}")
        if r in seen_rows:
            raise ValueError(f"gdn_varlen_chunk duplicate checkpoint for row {r}")
        if not 1 <= off < row_lengths[r]:
            raise ValueError(f"gdn_varlen_chunk checkpoint offset {off} must be in 1..{row_lengths[r] - 1}")
        seen_rows.add(r)

    if not query.is_cuda or max(row_lengths) <= SMALL_PREFILL_MAX_LEN:
        if ckpt_count:
            offs = [-1] * rows
            cmap = [0] * rows
            for idx, (r, off) in enumerate(ckpt_entries):
                offs[r] = off
                cmap[r] = idx
            c_off_t = torch.tensor(offs, dtype=torch.int64, device=device)
            c_map_t = torch.tensor(cmap, dtype=torch.int64, device=device)
            return gdn_varlen_recurrent(
                query, key, value, decay, beta, initial_state, cu_seqlens,
                ckpt_offsets=c_off_t, ckpt_map=c_map_t, ckpt_count=ckpt_count, pdl=pdl,
            )
        out, ht = gdn_varlen_recurrent(query, key, value, decay, beta, initial_state, cu_seqlens, pdl=pdl)
        return out, ht, None

    batch, tokens, num_k_heads, key_dim = query.shape
    num_v_heads, value_dim = value.shape[2], value.shape[3]
    if batch != 1 or value.shape[:2] != (1, tokens) or key.shape != query.shape:
        raise ValueError("gdn_varlen_chunk expects packed [1, T, H, D] inputs")
    if (
        num_v_heads % num_k_heads
        or value_dim % _BV
        or (value_dim & (value_dim - 1))
        or (key_dim & (key_dim - 1))
    ):
        raise ValueError(f"unsupported GDN geometry Hk={num_k_heads} Hv={num_v_heads} K={key_dim} V={value_dim}")

    q = query.contiguous()
    k = key.contiguous()
    v = value.contiguous()
    g = decay.contiguous()
    b = beta.contiguous()
    h0 = initial_state.contiguous()
    cu = cu_seqlens.to(dtype=torch.int64, device=device).contiguous()

    # Build chunk index tables on host (tiny: <= 576 entries at 36k).
    chunk_offs = [0]
    chunk_seq, chunk_loc = [], []
    for r, length in enumerate(row_lengths):
        nt = (length + CHUNK_SIZE - 1) // CHUNK_SIZE
        chunk_seq.extend([r] * nt)
        chunk_loc.extend(range(nt))
        chunk_offs.append(chunk_offs[-1] + nt)
    total_chunks = chunk_offs[-1]

    chunk_off_t = torch.tensor(chunk_offs, dtype=torch.int64, device=device)
    chunk_seq_t = torch.tensor(chunk_seq, dtype=torch.int32, device=device)
    chunk_loc_t = torch.tensor(chunk_loc, dtype=torch.int32, device=device)

    has_ckpt = ckpt_count > 0
    ckpt_chunk_host = [-1] * rows
    ckpt_map_host = [0] * rows
    unaligned: list[tuple[int, int, int, int]] = []  # (ckpt_idx, row, base_tok, rem_toks)
    row_starts = [0]
    for length in row_lengths[:-1]:
        row_starts.append(row_starts[-1] + length)
    for idx, (r, off) in enumerate(ckpt_entries):
        base_chunk, rem = divmod(off, CHUNK_SIZE)
        ckpt_chunk_host[r] = base_chunk
        ckpt_map_host[r] = idx
        if rem:
            unaligned.append((idx, r, row_starts[r] + base_chunk * CHUNK_SIZE, rem))

    ckpt_chunk_t = torch.tensor(ckpt_chunk_host, dtype=torch.int32, device=device) if has_ckpt else chunk_seq_t
    ckpt_map_t = torch.tensor(ckpt_map_host, dtype=torch.int32, device=device) if has_ckpt else chunk_seq_t

    work_dtype = v.dtype
    g_cum = torch.empty((1, tokens, num_v_heads), dtype=torch.float32, device=device)
    a_buf = torch.empty((total_chunks, num_v_heads, CHUNK_SIZE, CHUNK_SIZE), dtype=torch.float32, device=device)
    a_inv = torch.empty((total_chunks, num_v_heads, CHUNK_SIZE, CHUNK_SIZE), dtype=work_dtype, device=device)
    w = torch.empty((1, tokens, num_v_heads, key_dim), dtype=work_dtype, device=device)
    u = torch.empty((1, tokens, num_v_heads, value_dim), dtype=work_dtype, device=device)
    h = torch.empty((total_chunks, num_v_heads, key_dim, value_dim), dtype=work_dtype, device=device)
    v_new = torch.empty((1, tokens, num_v_heads, value_dim), dtype=work_dtype, device=device)
    ht = torch.empty((rows, num_v_heads, key_dim, value_dim), dtype=torch.float32, device=device)
    ckpt_out = (
        torch.empty((ckpt_count, num_v_heads, key_dim, value_dim), dtype=torch.float32, device=device)
        if has_ckpt
        else None
    )
    out = torch.empty_like(v)

    use_pdl = pdl and q.is_cuda
    launch = {"launch_pdl": True} if use_pdl else {}
    cast(Any, _gdn_chunk_kkt_kernel)[(total_chunks, num_v_heads)](
        k, g, b, cu, chunk_seq_t, chunk_loc_t, g_cum, a_buf,
        k.stride(1), g.stride(1), b.stride(1),
        HK=num_k_heads, HV=num_v_heads, K=key_dim, BT=CHUNK_SIZE,
        USE_PDL=use_pdl,
        num_warps=4,
        **launch,
    )
    cast(Any, _gdn_chunk_solve_tril_kernel)[(total_chunks, num_v_heads)](
        a_buf, a_inv,
        HV=num_v_heads, BT=CHUNK_SIZE,
        USE_PDL=use_pdl,
        num_warps=4,
        **launch,
    )
    del a_buf
    cast(Any, _gdn_chunk_wu_kernel)[(total_chunks, num_v_heads)](
        a_inv, k, v, g_cum, b, cu, chunk_seq_t, chunk_loc_t, w, u,
        k.stride(1), v.stride(1), b.stride(1),
        HK=num_k_heads, HV=num_v_heads, K=key_dim, V=value_dim, BT=CHUNK_SIZE,
        USE_PDL=use_pdl,
        num_warps=4,
        **launch,
    )
    del a_inv
    cast(Any, _gdn_chunk_fwd_h_ckpt_kernel)[(value_dim // _BV, rows * num_v_heads)](
        k, w, u, g_cum, h0, h, v_new, ht, cu, chunk_off_t,
        ckpt_chunk_t, ckpt_map_t, ckpt_out if has_ckpt else ht,
        k.stride(1),
        HK=num_k_heads, HV=num_v_heads, K=key_dim, V=value_dim, BT=CHUNK_SIZE, BV=_BV,
        HAS_CKPT=has_ckpt,
        USE_PDL=use_pdl,
        num_warps=4,
        **launch,
    )
    bv_o = value_dim if value_dim <= 128 else 64
    cast(Any, _gdn_chunk_fwd_o_kernel)[(value_dim // bv_o, total_chunks, num_v_heads)](
        q, k, v_new, h, g_cum, out, cu, chunk_seq_t, chunk_loc_t,
        q.stride(1), k.stride(1), out.stride(1),
        key_dim**-0.5,
        HK=num_k_heads, HV=num_v_heads, K=key_dim, V=value_dim, BT=CHUNK_SIZE, BV=bv_o,
        USE_PDL=use_pdl,
        num_warps=8 if bv_o >= 128 else 4,
        **launch,
    )

    if unaligned:
        assert ckpt_out is not None
        for idx, _, base_tok, rem in unaligned:
            seg_cu = torch.tensor([0, rem], dtype=torch.int64, device=device)
            _, advanced = gdn_varlen_recurrent(
                q[:, base_tok : base_tok + rem],
                k[:, base_tok : base_tok + rem],
                v[:, base_tok : base_tok + rem],
                g[:, base_tok : base_tok + rem],
                b[:, base_tok : base_tok + rem],
                ckpt_out[idx : idx + 1],
                seg_cu,
            )
            ckpt_out[idx] = advanced[0]

    return out, ht, ckpt_out


def compile_gdn_varlen_recurrent(
    device: torch.device,
    *,
    num_key_heads: int,
    num_value_heads: int,
    key_dim: int,
    value_dim: int,
    dtype: torch.dtype = torch.bfloat16,
) -> None:
    """Compile the varlen GDN kernel ahead of time so serving sees zero Triton JIT."""
    with torch.cuda.device(device):
        q = torch.empty((1, 1, num_key_heads, key_dim), dtype=dtype, device=device)
        v = torch.empty((1, 1, num_value_heads, value_dim), dtype=dtype, device=device)
        g = torch.empty((1, 1, num_value_heads), dtype=torch.float32, device=device)
        b = torch.empty((1, 1, num_value_heads), dtype=dtype, device=device)
        h = torch.empty((1, num_value_heads, key_dim, value_dim), dtype=torch.float32, device=device)
        cu = torch.tensor([0, 1], dtype=torch.int64, device=device)
        gdn_varlen_recurrent(q, q, v, g, b, h, cu)


__all__ = [
    "CHUNK_SIZE",
    "MODES",
    "MODE_ENV",
    "PDL_KERNELS",
    "SMALL_PREFILL_MAX_LEN",
    "compile_gdn_varlen_recurrent",
    "gdn_varlen_chunk",
    "gdn_varlen_conv_silu",
    "gdn_varlen_recurrent",
    "gdn_varlen_recurrent_reference",
    "prefill_mode",
]
