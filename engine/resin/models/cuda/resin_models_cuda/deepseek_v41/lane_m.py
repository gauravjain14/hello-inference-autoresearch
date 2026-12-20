"""Lane M: decode-step structure for the sm90 runner (fused glue kernels, overlap, PDL).

Every change is behind an environment flag so one image can A/B it; the defaults are chosen by measurement and
recorded in docs/lane_m_notes.md (set a flag's variable to 0 to restore the stage-1 path). Read once per process.
"""

from __future__ import annotations

import math
import os
from functools import cache
from typing import NamedTuple

_FLAGS = {
    # Fused shifted-HC transition (expand + prenorm mixes + Sinkhorn + collapse + RMSNorm) for decode/verify/draft.
    "fused_hc": ("RESIN_M_FUSED_HC", "1"),
    # stack-1203: prompt rows take the fused HC transitions too (default: torch arithmetic, five launches and an FP32
    # [rows, 4, 4, dim] product per boundary).
    "prefill_hc": ("RESIN_STACK_PREFILL_HC", "0"),
    # stack-1203: with one attention replica, a prompt chunk that holds no row of the replay suffix stops at the prefill
    # boundary instead of running the later layers on one placeholder row nothing reads.
    "skip_placeholder": ("RESIN_STACK_SKIP_PLACEHOLDER", "0"),
    # stack-1203: decode rows that every expert rank already holds (one context-parallel replica) run each rank's own
    # experts in place and add the partial rows with one all-reduce, instead of dispatch, combine and broadcast.
    "cp_moe_reduce": ("RESIN_STACK_CP_MOE_REDUCE", "0"),
    # stack-1203: prompt rows' router logits from DeepGEMM's BF16 GEMM with FP32 output (not batch invariant).
    "prefill_router_gemm": ("RESIN_STACK_PREFILL_ROUTER_GEMM", "0"),
    # Batch-invariant FP32 router (router.route) for every row: decode, prefill and mixed steps.
    "fused_gate": ("RESIN_M_FUSED_GATE", "1"),
    # The router's chunk logits as register-blocked FP32 dots (router._router_dot_logits): still batch invariant, a
    # different summation order inside each 512-wide chunk than _router_chunk_logits (so not bit-identical to it).
    "router_dot": ("RESIN_M_ROUTER_DOT", "0"),
    # The router's logits from one BF16 x BF16 -> FP32 tensor-core GEMM (cuBLAS, as vLLM's GateLinear above 16 rows),
    # then the same select kernel: deterministic (replay equals eager), not batch invariant.
    "router_tc": ("RESIN_M_ROUTER_TC", "0"),
    # The FP8 indexer's candidate mask (vllm_indexer.apply_candidate_mask) and its flags stop at each row's causal end
    # instead of covering the decode graph's full logits width; the top-k after it reads only columns below the end.
    "mask_to_length": ("RESIN_M_MASK_TO_LENGTH", "0"),
    # vllm_moe.moe_align_block_size in one launch for up to 2,048 routes (vllm_moe._align_small: the fills, local
    # counts, padded plan, block ids, route scatter and scatter index in one program), instead of three kernels and
    # three fills per MoE layer.
    "fused_align": ("RESIN_M_FUSED_ALIGN", "0"),
    # The FP8 indexer's CED candidate source (vllm_indexer.select_candidate_blocks) scores only each row's visible blocks
    # and takes their top 2,048 with DeepSelect bounded by the row's block count, instead of the decode graph's full
    # width and torch.topk; the same set except where block maxima tie at the 2,048th place.
    "source_to_length": ("RESIN_M_SOURCE_TO_LENGTH", "0"),
    # The FP8 indexer's decode logits from shared_k_logits (each sequence's index K read once for its next_n verify
    # rows) instead of DeepGEMM's paged MQA logits over rows flattened to next_n = 1. Not bit-identical to DeepGEMM.
    "shared_k_logits": ("RESIN_M_SHARED_K_LOGITS", "0"),
    # Shared expert on a side stream (captured fork/join) during decode graphs.
    "shared_overlap": ("RESIN_M_SHARED_OVERLAP", "1"),
    # Programmatic dependent launch on lane M's own kernels.
    "pdl": ("RESIN_M_PDL", "0"),
    # One launch for the routed-MoE input: clone + fake quant + expert id remap (hopper.w4a16_moe).
    "fused_moe_prep": ("RESIN_M_FUSED_MOE_PREP", "1"),
    # Shared expert as one merged W1|W3 projection + fused SwiGLU.
    "fused_shared": ("RESIN_M_FUSED_SHARED", "1"),
    # Attention glue around the sm90 sparse-attention stand-in: RoPE copy, inverse RoPE, index build.
    "fused_attn_glue": ("RESIN_M_FUSED_ATTN_GLUE", "1"),
    # DSpark commit: the three stages' KV projections of the same hidden as one GEMM.
    "merged_mtp_kv": ("RESIN_M_MERGED_MTP_KV", "1"),
    # DSpark Markov loop: fused head GEMV + logit add + split argmax per draft position (lane_m_draft).
    "fused_markov": ("RESIN_M_FUSED_MARKOV", "0"),
    # Lane KF: the fused HC transition's kernel B also writes the block-32 E4M3/UE8M0 cast of its output, which the
    # next TileLang block-32 projection (attention Q-A+KV, shared expert W1|W3) takes instead of running act_quant.
    "hc_quant": ("RESIN_KF_HC_QUANT", "0"),
    # Lane KF: a decode MoE block returns its routed and shared-expert rows unsummed (hc.FfnParts); the next fused HC
    # transition's kernel A adds them, in place of MoE.forward's `y += shared` launch.
    "moe_epilogue": ("RESIN_KF_MOE_EPILOGUE", "0"),
    # Lane v2: block-32 FP8 projections above 64 rows (and up to RESIN_M_FP8_MANY_ROWS_MAX) cast the activations once
    # and run the FP8 MMA with per-32 promotion on 128-row tiles, reading the e4m3 weights as they are, instead of
    # widening weights and activations to BF16 copies on every call (sm90/k3_fp8_gemm.py plan()).
    "fp8_many_rows": ("RESIN_M_FP8_MANY_ROWS", "0"),
    # Lane v2: the wide block-32 FP8 projections (one group, N x K >= sm90/k3_fp8_gemm.HUMMING_MIN_NK) run vLLM v0.33's
    # dense path for this model on Hopper (HummingMxfp8LinearKernel, with its SM90 fallback to BF16 inputs): Humming's
    # W8A16 GEMM on the e4m3 weights with per-row per-32 UE8M0 scales, at every row count, the weights converted once
    # at load into the checkpoint buffer. Not the checkpoint's activation cast: a quality gate, not bits.
    "fp8_humming": ("RESIN_M_FP8_HUMMING", "0"),
    # Neon: routed-expert partial sums stored in BF16 (16-warp BLOCK_K=4096 combine + half all-reduce bytes).
    "moe_reduce_bf16": ("RESIN_M_MOE_REDUCE_BF16", "0"),
    # Neon v6 ForgeMegakernel: single-launch 1-CTA-per-row fused HC (HC_A + Sinkhorn + HC_B + RMSNorm + block32 quant).
    "hc_fused": ("RESIN_M_HC_FUSED", "0"),
    # Neon v6 ForgeMegakernel: M-adaptive Humming dense FP8 (use _block32 for M<=64, ordered Humming for M>64).
    "fp8_humming_adaptive": ("RESIN_M_FP8_HUMMING_ADAPTIVE", "0"),
    # Neon v8 ForgeMegakernel: cache pre-dequantized BF16 weights for small (<MIN_NK) FP8 projections at M>64.
    "fp8_cache_small_bf16": ("RESIN_M_FP8_CACHE_SMALL_BF16", "0"),
    # Neon v8 ForgeMegakernel: skip BF16->FP8->BF16 fake quant on cached-BF16 small dense projections (matches Humming W8A16).
    "fp8_skip_fake_quant": ("RESIN_M_FP8_SKIP_FAKE_QUANT", "0"),
    # Neon M10 (prefill host gap): hc_transition re-reads ~14 RESIN_M_HC_* variables (plus RESIN_M_HC_PDL once per
    # launch) from os.environ on every call and makes 8 allocator calls; a 4096-row prefill chunk runs it 81 times on a
    # CPU-dispatch-bound step (~116 us GPU per call). Resolve the knobs once per process and carve the FP32 mixes and
    # partial sums out of two allocations. Same kernels, same arguments: bit-identical outputs.
    "hc_host_fast": ("RESIN_M_HC_HOST_FAST", "0"),
    # Neon M9 (decode launch compression, CUPTI neon-tp4-v8 b=16: 1526 kernels/step). Each removes one dependent
    # launch per layer from the decode/verify graphs and is bit-identical to the path it replaces:
    #   bmm_strided_out: the grouped O-A's BF16 dequant path (RESIN_M_FP8_GROUPED_BMM, rows > 64) lets cuBLAS write
    #     [M, G, N] through a strided C view instead of bmm into [G, M, N] + a strided copy_ (at::native
    #     elementwise_kernel direct_copy, 42.8 launches and 119 us per b=16 step).
    #   hc_quant128: the FFN-side HC transition (fused kernel or kernel B) also writes vLLM's per-token 128-group
    #     UE8M0 FP8 cast of its output; vllm_moe.per_token_group_quant_fp8 takes it instead of launching
    #     _per_token_group_quant_fp8_ue8m0 (40.9 launches per step at every batch size).
    "bmm_strided_out": ("RESIN_M_BMM_STRIDED_OUT", "0"),
    "hc_quant128": ("RESIN_M_HC_QUANT128", "0"),
    # Neon M6 (collective barrier skew: the replicated-row MoE all-reduce waits for the rank whose contiguous expert
    # shard drew the most active experts). Each rank loads a per-layer popularity-balanced expert set instead
    # (expert_placement.py: LPT on measured route counts; RESIN_M_MOE_PLACEMENT_FILE overrides the bundled counts) and
    # the routed kernels find its experts through vLLM's expert_map, as they already do. Requires the replicated-row
    # vLLM MoE path (RESIN_STACK_CP_MOE_REDUCE=1, ARC_HOPPER_MOE=vllm); RoutedExperts refuses any other.
    "moe_placement": ("RESIN_M_MOE_PLACEMENT", "0"),
    # Coalesce per-layer prefill CUDA graphs into two coarse regions per layer (HC_attn+project+query;
    # finish+HC_ffn+ffn) with ping-pong residual buffers and padded FFN buckets.
    "coalesced_prefill": ("RESIN_M_COALESCED_PREFILL", "1"),
    # Exact Hopper sm_90a block-32 FP8 WGMMA (m64n192k32, scale_d=0 per 32-K block, outer FP32 promotion) for M>512.
    "fp8_prefill_wgmma": ("RESIN_M_FP8_PREFILL_WGMMA", "0"),
    # Cache pre-dequantized BF16 weights before Humming transform for medium-large dense projections (10M <= NK <= 20M:
    # wq_b, wq_b_idx, wo_b) and cap Humming at M<=512 so M>512 prefill runs cached BF16 cuBLAS directly.
    "fp8_cache_prefill_bf16": ("RESIN_M_FP8_CACHE_PREFILL_BF16", "0"),
    # On-the-fly vectorized 128-bit CUDA FP8->BF16 weight dequant + cuBLAS BF16 for M>512 medium-large dense
    # projections (10M <= NK <= 20M: wq_b, wq_b_idx, wo_b), capping Humming at M<=512 without storing ~1.8 GB/GPU of
    # duplicate BF16 weights in HBM (bit-identical to fp8_cache_prefill_bf16, freeing HBM for the KV slab pool).
    "fp8_prefill_otf_bf16": ("RESIN_M_FP8_PREFILL_OTF_BF16", "0"),
    # Use already-resident small cached BF16 weights (RESIN_M_FP8_CACHE_SMALL_BF16=1: qkv, shared_w13, shared_w2, wo_a;
    # zero extra HBM) with exact block-32 activation fake-quant + cuBLAS mm/bmm for M<=64 (M>16 or K<1024).
    "fp8_cached_bf16_all_rows": ("RESIN_M_FP8_CACHED_BF16_ALL_ROWS", "0"),
    # 2-launch deterministic multi-CTA counting-sort MoE route alignment for numel > FUSED_ALIGN_ROUTES.
    "prefill_align_fast": ("RESIN_M_PREFILL_ALIGN_FAST", "0"),
}


@cache
def flag(name: str) -> bool:
    env, default = _FLAGS[name]
    return os.environ.get(env, default) not in ("0", "", "false", "off")


def flags() -> dict[str, bool]:
    return {name: flag(name) for name in _FLAGS}


# ----------------------------------------------------------------------------------------------------------------
# PDL helpers. Lane M kernels call gdc_wait() before touching their predecessor's outputs and
# gdc_launch_dependents() once their own reads of predecessor data are issued. Launched with launch_pdl=True, stream
# capture turns their incoming edge into a programmatic edge, so their prologue (weight loads, index math) overlaps
# the previous kernel's tail. Without PDL both intrinsics are no-ops.

import torch  # noqa: E402
import triton  # noqa: E402
import triton.language as tl  # noqa: E402

try:
    from triton.language.extra.cuda import gdc_launch_dependents, gdc_wait  # noqa: E402

    _HAS_GDC = True
except Exception:  # noqa: BLE001
    _HAS_GDC = False

    @triton.jit
    def gdc_wait():
        pass

    @triton.jit
    def gdc_launch_dependents():
        pass


PDL_OVERRIDE: bool | None = None  # tests: force PDL on/off regardless of RESIN_M_PDL


def pdl_enabled() -> bool:
    return _HAS_GDC and (flag("pdl") if PDL_OVERRIDE is None else PDL_OVERRIDE)


def _launch(kernel, grid, *args, **kwargs):
    if pdl_enabled():
        return kernel[grid](*args, launch_pdl=True, **kwargs)
    return kernel[grid](*args, **kwargs)


# ----------------------------------------------------------------------------------------------------------------
# Fused shifted-HC transition (sm90). Same semantics as DeepGEMM's sm100 mega_mhc / Block.forward's non-lazy path:
#   residual' = post_old * output + sum_i comb_old[i, j] * residual[i]          (skipped for a fresh transition)
#   mixes     = (flatten(residual') @ fn^T) * rsqrt(mean(residual'^2) + eps)   (FP32, like inference/model.py)
#   pre, post, comb = split_sinkhorn(mixes)
#   value     = RMSNorm(bf16(sum_j pre_shift[j] * residual'[j])) * weight
# Two kernels: A is split over the hidden dimension (each program owns BLOCK_D columns of every stream, for all rows
# of its row block, so the expand, prenorm partial dot products and the collapse never leave registers); B reduces
# the per-chunk partials, runs Sinkhorn (column-chunk 0) and normalizes its slice of the collapsed value in place.


@triton.jit
def _hc_stream(j: tl.constexpr, x0, x1, x2, x3, o, fnj, comb_ptr, post_ptr, pre_ptr, newres_ptr, rows64, rmask, cols,
               acc, sq, val, D: tl.constexpr, HAS_POST: tl.constexpr, PREC: tl.constexpr = "ieee"):
    if HAS_POST:
        cb = comb_ptr + rows64 * 16 + j
        c0 = tl.load(cb + 0, mask=rmask, other=0.0)
        c1 = tl.load(cb + 4, mask=rmask, other=0.0)
        c2 = tl.load(cb + 8, mask=rmask, other=0.0)
        c3 = tl.load(cb + 12, mask=rmask, other=0.0)
        p = tl.load(post_ptr + rows64 * 4 + j, mask=rmask, other=0.0)
        mixed = c0[:, None] * x0 + c1[:, None] * x1 + c2[:, None] * x2 + c3[:, None] * x3
        vb = (p[:, None] * o + mixed).to(tl.bfloat16)
        tl.store(newres_ptr + rows64[:, None] * (4 * D) + j * D + cols[None, :], vb, mask=rmask[:, None])
        v = vb.to(tl.float32)
    else:
        if j == 0:
            v = x0
        elif j == 1:
            v = x1
        elif j == 2:
            v = x2
        else:
            v = x3
    sq += tl.sum(v * v, axis=1)
    acc += tl.dot(v, fnj, input_precision=PREC)
    pj = tl.load(pre_ptr + rows64 * 4 + j, mask=rmask, other=0.0)
    val += pj[:, None] * v
    return acc, sq, val


@triton.jit
def _moe_sum(routed, shared):
    """Lane KF (RESIN_KF_MOE_EPILOGUE): the MoE block output bf16(bf16(routed) + shared) in FP32, the roundings of
    MoE.forward's `y = routed.to(bf16); y += shared` (routed FP32 or BF16, shared BF16)."""
    return (routed.to(tl.bfloat16).to(tl.float32) + shared.to(tl.float32)).to(tl.bfloat16).to(tl.float32)


@triton.jit
def _hc_row_stream(fnj, v, acc, sq):
    """One stream of one row: FP32 products with the [NMIX_P2, BLOCK_D] weight slice, reduced along BLOCK_D."""
    return acc + tl.sum(fnj * v[None, :], axis=1), sq + tl.sum(v * v, axis=0)


@triton.jit
def _hc_transition_a_rows(
    out_ptr, shared_ptr, res_ptr, post_ptr, comb_ptr, pre_ptr, fn_ptr,
    newres_ptr, val_ptr, pmix_ptr, psq_ptr, pcsq_ptr,
    R, D: tl.constexpr, HAS_POST: tl.constexpr, NMIX: tl.constexpr, NMIX_P2: tl.constexpr, BLOCK_D: tl.constexpr,
    HAS_SHARED: tl.constexpr,
):
    """Decode rows (R <= HC_ROWS): per-row broadcast multiply + reduction instead of an FMA dot."""
    pid_d = tl.program_id(0)
    cols = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
    mix = tl.arange(0, NMIX_P2)
    mmask = mix < NMIX
    fbase = fn_ptr + mix[:, None] * (4 * D) + cols[None, :]
    fn0 = tl.load(fbase + 0 * D, mask=mmask[:, None], other=0.0)
    fn1 = tl.load(fbase + 1 * D, mask=mmask[:, None], other=0.0)
    fn2 = tl.load(fbase + 2 * D, mask=mmask[:, None], other=0.0)
    fn3 = tl.load(fbase + 3 * D, mask=mmask[:, None], other=0.0)
    gdc_wait()
    pbase = pid_d.to(tl.int64) * R
    for r in range(R):
        rb = res_ptr + r.to(tl.int64) * (4 * D) + cols
        x0 = tl.load(rb + 0 * D).to(tl.float32)
        x1 = tl.load(rb + 1 * D).to(tl.float32)
        x2 = tl.load(rb + 2 * D).to(tl.float32)
        x3 = tl.load(rb + 3 * D).to(tl.float32)
        if HAS_POST:
            o = tl.load(out_ptr + r.to(tl.int64) * D + cols).to(tl.float32)
            if HAS_SHARED:
                o = _moe_sum(o, tl.load(shared_ptr + r.to(tl.int64) * D + cols))
            cb = comb_ptr + r * 16
            pb = post_ptr + r * 4
            nb = newres_ptr + r.to(tl.int64) * (4 * D) + cols
            v0 = (tl.load(pb + 0) * o + (tl.load(cb + 0) * x0 + tl.load(cb + 4) * x1 + tl.load(cb + 8) * x2
                                         + tl.load(cb + 12) * x3)).to(tl.bfloat16)
            v1 = (tl.load(pb + 1) * o + (tl.load(cb + 1) * x0 + tl.load(cb + 5) * x1 + tl.load(cb + 9) * x2
                                         + tl.load(cb + 13) * x3)).to(tl.bfloat16)
            v2 = (tl.load(pb + 2) * o + (tl.load(cb + 2) * x0 + tl.load(cb + 6) * x1 + tl.load(cb + 10) * x2
                                         + tl.load(cb + 14) * x3)).to(tl.bfloat16)
            v3 = (tl.load(pb + 3) * o + (tl.load(cb + 3) * x0 + tl.load(cb + 7) * x1 + tl.load(cb + 11) * x2
                                         + tl.load(cb + 15) * x3)).to(tl.bfloat16)
            tl.store(nb + 0 * D, v0)
            tl.store(nb + 1 * D, v1)
            tl.store(nb + 2 * D, v2)
            tl.store(nb + 3 * D, v3)
            x0, x1, x2, x3 = v0.to(tl.float32), v1.to(tl.float32), v2.to(tl.float32), v3.to(tl.float32)
        acc = tl.zeros((NMIX_P2,), dtype=tl.float32)
        sq = tl.zeros((), dtype=tl.float32)
        acc, sq = _hc_row_stream(fn0, x0, acc, sq)
        acc, sq = _hc_row_stream(fn1, x1, acc, sq)
        acc, sq = _hc_row_stream(fn2, x2, acc, sq)
        acc, sq = _hc_row_stream(fn3, x3, acc, sq)
        prb = pre_ptr + r * 4
        val = tl.load(prb + 0) * x0 + tl.load(prb + 1) * x1 + tl.load(prb + 2) * x2 + tl.load(prb + 3) * x3
        vb = val.to(tl.bfloat16)
        tl.store(val_ptr + r.to(tl.int64) * D + cols, vb)
        vf = vb.to(tl.float32)
        tl.store(pmix_ptr + (pbase + r) * NMIX_P2 + mix, acc)
        tl.store(psq_ptr + pbase + r, sq)
        tl.store(pcsq_ptr + pbase + r, tl.sum(vf * vf, axis=0))
    gdc_launch_dependents()


def _hc_pdl_enabled() -> bool:
    raw = os.environ.get("RESIN_M_HC_PDL", "").strip().lower()
    if raw in ("0", "false", "off"):
        return False
    if raw in ("1", "true", "on"):
        return _HAS_GDC
    return pdl_enabled()


def _launch_hc(kernel, grid, *args, pdl: bool | None = None, **kwargs):
    """`pdl`: the caller's resolved HC PDL decision (hc_host_fast); None reads RESIN_M_HC_PDL for this launch."""
    if _hc_pdl_enabled() if pdl is None else pdl:
        return kernel[grid](*args, launch_pdl=True, **kwargs)
    return kernel[grid](*args, **kwargs)


@triton.jit
def _hc_transition_a(
    out_ptr, shared_ptr, res_ptr, post_ptr, comb_ptr, pre_ptr, fn_ptr,
    newres_ptr, val_ptr, pmix_ptr, psq_ptr, pcsq_ptr,
    R, D: tl.constexpr, HAS_POST: tl.constexpr, NMIX: tl.constexpr, NMIX_P2: tl.constexpr,
    BLOCK_R: tl.constexpr, BLOCK_D: tl.constexpr, HAS_SHARED: tl.constexpr, PREC: tl.constexpr = "ieee",
    LAZY_FN: tl.constexpr = False,
):
    pid_d = tl.program_id(0)
    pid_r = tl.program_id(1)
    cols = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
    rows = pid_r * BLOCK_R + tl.arange(0, BLOCK_R)
    rmask = rows < R
    mix = tl.arange(0, NMIX_P2)
    mmask = mix < NMIX
    rows64 = rows.to(tl.int64)
    fbase = fn_ptr + mix[None, :] * (4 * D) + cols[:, None]
    if not LAZY_FN:
        # Prologue: this chunk's prenorm weights (FP32, [NMIX, 4 * D] row-major) do not depend on the predecessor.
        fn0 = tl.load(fbase + 0 * D, mask=mmask[None, :], other=0.0)
        fn1 = tl.load(fbase + 1 * D, mask=mmask[None, :], other=0.0)
        fn2 = tl.load(fbase + 2 * D, mask=mmask[None, :], other=0.0)
        fn3 = tl.load(fbase + 3 * D, mask=mmask[None, :], other=0.0)
    else:
        fn0 = tl.load(fbase + 0 * D, mask=mmask[None, :], other=0.0)
    gdc_wait()
    rbase = res_ptr + rows64[:, None] * (4 * D) + cols[None, :]
    x0 = tl.load(rbase + 0 * D, mask=rmask[:, None], other=0.0).to(tl.float32)
    x1 = tl.load(rbase + 1 * D, mask=rmask[:, None], other=0.0).to(tl.float32)
    x2 = tl.load(rbase + 2 * D, mask=rmask[:, None], other=0.0).to(tl.float32)
    x3 = tl.load(rbase + 3 * D, mask=rmask[:, None], other=0.0).to(tl.float32)
    if HAS_POST:
        o = tl.load(out_ptr + rows64[:, None] * D + cols[None, :], mask=rmask[:, None], other=0.0).to(tl.float32)
        if HAS_SHARED:
            o = _moe_sum(o, tl.load(shared_ptr + rows64[:, None] * D + cols[None, :], mask=rmask[:, None], other=0.0))
    else:
        o = x0
    acc = tl.zeros((BLOCK_R, NMIX_P2), dtype=tl.float32)
    sq = tl.zeros((BLOCK_R,), dtype=tl.float32)
    val = tl.zeros((BLOCK_R, BLOCK_D), dtype=tl.float32)
    acc, sq, val = _hc_stream(0, x0, x1, x2, x3, o, fn0, comb_ptr, post_ptr, pre_ptr, newres_ptr, rows64, rmask, cols,
                              acc, sq, val, D, HAS_POST, PREC)
    if LAZY_FN:
        fn1 = tl.load(fbase + 1 * D, mask=mmask[None, :], other=0.0)
    acc, sq, val = _hc_stream(1, x0, x1, x2, x3, o, fn1, comb_ptr, post_ptr, pre_ptr, newres_ptr, rows64, rmask, cols,
                              acc, sq, val, D, HAS_POST, PREC)
    if LAZY_FN:
        fn2 = tl.load(fbase + 2 * D, mask=mmask[None, :], other=0.0)
    acc, sq, val = _hc_stream(2, x0, x1, x2, x3, o, fn2, comb_ptr, post_ptr, pre_ptr, newres_ptr, rows64, rmask, cols,
                              acc, sq, val, D, HAS_POST, PREC)
    if LAZY_FN:
        fn3 = tl.load(fbase + 3 * D, mask=mmask[None, :], other=0.0)
    acc, sq, val = _hc_stream(3, x0, x1, x2, x3, o, fn3, comb_ptr, post_ptr, pre_ptr, newres_ptr, rows64, rmask, cols,
                              acc, sq, val, D, HAS_POST, PREC)
    vb = val.to(tl.bfloat16)
    tl.store(val_ptr + rows64[:, None] * D + cols[None, :], vb, mask=rmask[:, None])
    vf = vb.to(tl.float32)
    csq = tl.sum(vf * vf, axis=1)
    pbase = pid_d.to(tl.int64) * R
    tl.store(pmix_ptr + (pbase + rows64[:, None]) * NMIX_P2 + mix[None, :], acc, mask=rmask[:, None])
    tl.store(psq_ptr + pbase + rows64, sq, mask=rmask)
    tl.store(pcsq_ptr + pbase + rows64, csq, mask=rmask)
    gdc_launch_dependents()


@triton.jit
def _hc_expand_collapse_large(
    out_ptr, shared_ptr, res_ptr, post_ptr, comb_ptr, pre_ptr,
    newres_ptr, val_ptr, pcsq_ptr,
    R, D: tl.constexpr, HAS_POST: tl.constexpr, BLOCK: tl.constexpr, HAS_SHARED: tl.constexpr,
):
    """Large-M expand + collapse + collapsed-sum-of-squares (no fn dot; DeepGEMM tf32_hc_prenorm_gemm computes
    the mixes and full residual squares at Hopper WGMMA speed)."""
    row = tl.program_id(0).to(tl.int64)
    pid = tl.program_id(1)
    cols = pid * BLOCK + tl.arange(0, BLOCK)
    gdc_wait()
    rb = res_ptr + row * (4 * D) + cols
    x0 = tl.load(rb + 0 * D).to(tl.float32)
    x1 = tl.load(rb + 1 * D).to(tl.float32)
    x2 = tl.load(rb + 2 * D).to(tl.float32)
    x3 = tl.load(rb + 3 * D).to(tl.float32)
    if HAS_POST:
        o = tl.load(out_ptr + row * D + cols).to(tl.float32)
        if HAS_SHARED:
            o = _moe_sum(o, tl.load(shared_ptr + row * D + cols))
        pb = post_ptr + row * 4
        cb = comb_ptr + row * 16
        nb = newres_ptr + row * (4 * D) + cols
        v0 = (tl.load(pb + 0) * o + (tl.load(cb + 0) * x0 + tl.load(cb + 4) * x1 + tl.load(cb + 8) * x2 + tl.load(cb + 12) * x3)).to(tl.bfloat16)
        v1 = (tl.load(pb + 1) * o + (tl.load(cb + 1) * x0 + tl.load(cb + 5) * x1 + tl.load(cb + 9) * x2 + tl.load(cb + 13) * x3)).to(tl.bfloat16)
        v2 = (tl.load(pb + 2) * o + (tl.load(cb + 2) * x0 + tl.load(cb + 6) * x1 + tl.load(cb + 10) * x2 + tl.load(cb + 14) * x3)).to(tl.bfloat16)
        v3 = (tl.load(pb + 3) * o + (tl.load(cb + 3) * x0 + tl.load(cb + 7) * x1 + tl.load(cb + 11) * x2 + tl.load(cb + 15) * x3)).to(tl.bfloat16)
        tl.store(nb + 0 * D, v0)
        tl.store(nb + 1 * D, v1)
        tl.store(nb + 2 * D, v2)
        tl.store(nb + 3 * D, v3)
        x0, x1, x2, x3 = v0.to(tl.float32), v1.to(tl.float32), v2.to(tl.float32), v3.to(tl.float32)
    prb = pre_ptr + row * 4
    vb = (tl.load(prb + 0) * x0 + tl.load(prb + 1) * x1 + tl.load(prb + 2) * x2 + tl.load(prb + 3) * x3).to(tl.bfloat16)
    tl.store(val_ptr + row * D + cols, vb)
    vf = vb.to(tl.float32)
    tl.store(pcsq_ptr + pid.to(tl.int64) * R + row, tl.sum(vf * vf, axis=0))
    gdc_launch_dependents()


@triton.jit
def _e4m3_bits(v):
    """FP32 values already clamped to [-448, 448] -> their E4M3 (fn) codes as uint8, rounded to nearest even like the
    hardware cast (cvt.rn.satfinite.e4m3x2.f32) on this range. Integer arithmetic, so the Triton interpreter (whose
    fp8 cast rounds wrongly at binade edges) and the GPU give the same bytes."""
    bits = v.to(tl.uint32, bitcast=True)
    sign = (bits >> 24) & 0x80
    mag = bits & 0x7FFFFFFF
    # Normal results (|v| >= 2^-6): drop 20 of the 23 mantissa bits with round-half-even; a carry moves into the
    # exponent field, and rebiasing 127 -> 7 subtracts 120 from it.
    normal = ((mag + 0x7FFFF + ((mag >> 20) & 1)) >> 20) - (120 << 3)
    # Subnormal results: multiples of 2^-9 (code 8 is 2^-6, the smallest normal). |v| * 512 is exact and below 8, so
    # adding and removing 2^23 rounds it to an integer, half to even.
    scaled = mag.to(tl.float32, bitcast=True) * 512.0
    sub = ((scaled + 8388608.0) - 8388608.0).to(tl.uint32)
    code = tl.where(mag >= (121 << 23), normal, sub)
    return (code | sign).to(tl.uint8)


@triton.jit
def _block32_cast(y, fp8_max_inv):
    """y [G, 32] FP32 holding BF16 values -> (E4M3 codes [G, 32] uint8, UE8M0 scale bytes [G] uint8): the checkpoint's
    act_quant(x, 32, "ue8m0") per 32-value block (amax clamped to 1e-4, scale 2^ceil(log2(amax / 448)) by exponent
    bits, quotient clamped to +-448), the same arithmetic as _moe_prep."""
    amax = tl.maximum(tl.max(tl.abs(y), axis=1), 1e-4)
    bits = (amax * fp8_max_inv).to(tl.uint32, bitcast=True)
    exp = ((bits >> 23) & 0xFF).to(tl.int32) - 127 + tl.where((bits & 0x7FFFFF) != 0, 1, 0)
    scale = ((exp + 127) << 23).to(tl.float32, bitcast=True)
    codes = _e4m3_bits(tl.clamp(y / scale[:, None], -448.0, 448.0))
    return codes, (exp + 127).to(tl.uint8)


@triton.jit
def _group128_cast(y, eps):
    """y [G, 128] FP32 holding BF16 values -> (E4M3 [G, 128] float8e4nv, FP32 power-of-two scales [G]): M9
    (RESIN_M_HC_QUANT128), vllm_moe._per_token_group_quant_fp8_ue8m0's arithmetic expression for expression (absmax
    clamped to eps, scale 2^ceil(log2(max(absmax / 448, 1e-10))), clamped quotient, hardware e4m3 cast), so the codes
    and scales are the bytes that kernel writes. Max is exact in any order, so the per-row reduction shape does not
    matter."""
    absmax = tl.maximum(tl.max(tl.abs(y), 1), eps)
    scale = tl.math.exp2(tl.ceil(tl.log2(tl.maximum(absmax * (1.0 / 448.0), 1e-10))))
    codes = tl.clamp(y / scale[:, None], -448.0, 448.0).to(tl.float8e4nv)
    return codes, scale


@triton.jit
def _hc_transition_b(
    val_ptr, w_ptr, pmix_ptr, psq_ptr, pcsq_ptr, scale_ptr, base_ptr,
    pre_out, post_out, comb_out, q_ptr, qs_ptr, q128_ptr, qs128_ptr,
    R, NCH, NCH_CSQ, eps_norm, hc_eps, fp8_max_inv, q128_eps,
    D: tl.constexpr, PMIX_STRIDE: tl.constexpr, NCH_P2: tl.constexpr, NCH_CSQ_P2: tl.constexpr,
    ITERS: tl.constexpr, BLOCK: tl.constexpr, QUANT: tl.constexpr, QUANT128: tl.constexpr = False,
):
    row = tl.program_id(0).to(tl.int64)
    pid = tl.program_id(1)
    cols = pid * BLOCK + tl.arange(0, BLOCK)
    w = tl.load(w_ptr + cols).to(tl.float32)
    ch_c = tl.arange(0, NCH_CSQ_P2)
    chm_c = ch_c < NCH_CSQ
    gdc_wait()
    csq = tl.sum(tl.load(pcsq_ptr + ch_c.to(tl.int64) * R + row, mask=chm_c, other=0.0), axis=0)
    rstd_c = 1.0 / tl.sqrt_rn(csq / D + eps_norm)
    x = tl.load(val_ptr + row * D + cols).to(tl.float32)
    y = ((x * rstd_c) * w).to(tl.bfloat16)
    tl.store(val_ptr + row * D + cols, y)
    if QUANT:  # lane KF: the next projection's block-32 activation cast, from the BF16 values just stored
        codes, exps = _block32_cast(tl.reshape(y.to(tl.float32), (BLOCK // 32, 32)), fp8_max_inv)
        tl.store(q_ptr + row * D + cols, tl.reshape(codes, (BLOCK,)))
        tl.store(qs_ptr + row * (D // 32) + pid * (BLOCK // 32) + tl.arange(0, BLOCK // 32), exps)
    if QUANT128:  # M9: vLLM MoE's per-token 128-group cast of the same BF16 values (the routed experts' input)
        c128, s128 = _group128_cast(tl.reshape(y.to(tl.float32), (BLOCK // 128, 128)), q128_eps)
        tl.store(q128_ptr + row * D + cols, tl.reshape(c128, (BLOCK,)))
        tl.store(qs128_ptr + row * (D // 128) + pid * (BLOCK // 128) + tl.arange(0, BLOCK // 128), s128)
    if pid == 0:
        ch = tl.arange(0, NCH_P2)
        chm = ch < NCH
        sq = tl.sum(tl.load(psq_ptr + ch.to(tl.int64) * R + row, mask=chm, other=0.0), axis=0)
        rstd = 1.0 / tl.sqrt_rn(sq / (4 * D) + eps_norm)
        j = tl.arange(0, 4)
        pb = pmix_ptr + (ch.to(tl.int64)[:, None] * R + row) * PMIX_STRIDE
        m_pre = tl.sum(tl.load(pb + j[None, :], mask=chm[:, None], other=0.0), axis=0) * rstd
        m_post = tl.sum(tl.load(pb + 4 + j[None, :], mask=chm[:, None], other=0.0), axis=0) * rstd
        k = tl.arange(0, 16)
        m_comb = tl.sum(tl.load(pb + 8 + k[None, :], mask=chm[:, None], other=0.0), axis=0) * rstd
        s0 = tl.load(scale_ptr + 0)
        s1 = tl.load(scale_ptr + 1)
        s2 = tl.load(scale_ptr + 2)
        pre = tl.sigmoid(m_pre * s0 + tl.load(base_ptr + j)) + hc_eps
        post = 2 * tl.sigmoid(m_post * s1 + tl.load(base_ptr + 4 + j))
        comb = tl.reshape(m_comb * s2 + tl.load(base_ptr + 8 + k), (4, 4))
        comb = tl.exp(comb - tl.max(comb, axis=1)[:, None])
        comb = comb / tl.sum(comb, axis=1)[:, None] + hc_eps
        comb = comb / (tl.sum(comb, axis=0)[None, :] + hc_eps)
        for _ in tl.static_range(ITERS - 1):
            comb = comb / (tl.sum(comb, axis=1)[:, None] + hc_eps)
            comb = comb / (tl.sum(comb, axis=0)[None, :] + hc_eps)
        tl.store(pre_out + row * 4 + j, pre)
        tl.store(post_out + row * 4 + j, post)
        tl.store(comb_out + row * 16 + k, tl.reshape(comb, (16,)))
    gdc_launch_dependents()


@triton.jit
def _hc_transition_fused(
    out_ptr, shared_ptr, res_ptr, post_ptr, comb_ptr, pre_ptr, fn_ptr, w_ptr,
    scale_ptr, base_ptr,
    newres_ptr, val_ptr, pre_out, post_out, comb_out, q_ptr, qs_ptr, q128_ptr, qs128_ptr,
    R, eps_norm, hc_eps, fp8_max_inv, q128_eps,
    D: tl.constexpr, HAS_POST: tl.constexpr, NMIX: tl.constexpr, NMIX_P2: tl.constexpr,
    BLOCK_D: tl.constexpr, ITERS: tl.constexpr, HAS_SHARED: tl.constexpr, QUANT: tl.constexpr,
    QUANT128: tl.constexpr = False,
):
    """Neon v6 ForgeMegakernel (M5): Single-launch 1-CTA-per-row fused HC transition.

    Collapses _hc_transition_a + Sinkhorn + _hc_transition_b + RMSNorm + optional block-32 FP8 cast
    into ONE kernel launch with ZERO pmix/psq/pcsq global buffers and L1/L2-resident val_ptr reuse.
    """
    row = tl.program_id(0).to(tl.int64)
    if row >= R:
        return
    mix = tl.arange(0, NMIX_P2)
    mmask = mix < NMIX
    offs = tl.arange(0, BLOCK_D)

    gdc_wait()

    if HAS_POST:
        pb = post_ptr + row * 4
        p0, p1, p2, p3 = tl.load(pb + 0), tl.load(pb + 1), tl.load(pb + 2), tl.load(pb + 3)
        cb = comb_ptr + row * 16
        c00, c10, c20, c30 = tl.load(cb + 0), tl.load(cb + 4), tl.load(cb + 8), tl.load(cb + 12)
        c01, c11, c21, c31 = tl.load(cb + 1), tl.load(cb + 5), tl.load(cb + 9), tl.load(cb + 13)
        c02, c12, c22, c32 = tl.load(cb + 2), tl.load(cb + 6), tl.load(cb + 10), tl.load(cb + 14)
        c03, c13, c23, c33 = tl.load(cb + 3), tl.load(cb + 7), tl.load(cb + 11), tl.load(cb + 15)
    prb = pre_ptr + row * 4
    pr0, pr1, pr2, pr3 = tl.load(prb + 0), tl.load(prb + 1), tl.load(prb + 2), tl.load(prb + 3)

    acc = tl.zeros((NMIX_P2,), dtype=tl.float32)
    sq = tl.zeros((), dtype=tl.float32)
    csq = tl.zeros((), dtype=tl.float32)

    rb_row = res_ptr + row * (4 * D)
    nb_row = newres_ptr + row * (4 * D)
    ob_row = out_ptr + row * D
    sb_row = shared_ptr + row * D
    vb_row = val_ptr + row * D

    for ch in range(0, D // BLOCK_D):
        cols = ch * BLOCK_D + offs
        x0 = tl.load(rb_row + 0 * D + cols).to(tl.float32)
        x1 = tl.load(rb_row + 1 * D + cols).to(tl.float32)
        x2 = tl.load(rb_row + 2 * D + cols).to(tl.float32)
        x3 = tl.load(rb_row + 3 * D + cols).to(tl.float32)
        if HAS_POST:
            o = tl.load(ob_row + cols).to(tl.float32)
            if HAS_SHARED:
                o = _moe_sum(o, tl.load(sb_row + cols))
            v0b = (p0 * o + (c00 * x0 + c10 * x1 + c20 * x2 + c30 * x3)).to(tl.bfloat16)
            v1b = (p1 * o + (c01 * x0 + c11 * x1 + c21 * x2 + c31 * x3)).to(tl.bfloat16)
            v2b = (p2 * o + (c02 * x0 + c12 * x1 + c22 * x2 + c32 * x3)).to(tl.bfloat16)
            v3b = (p3 * o + (c03 * x0 + c13 * x1 + c23 * x2 + c33 * x3)).to(tl.bfloat16)
            tl.store(nb_row + 0 * D + cols, v0b)
            tl.store(nb_row + 1 * D + cols, v1b)
            tl.store(nb_row + 2 * D + cols, v2b)
            tl.store(nb_row + 3 * D + cols, v3b)
            x0, x1, x2, x3 = v0b.to(tl.float32), v1b.to(tl.float32), v2b.to(tl.float32), v3b.to(tl.float32)

        fbase = fn_ptr + mix[:, None] * (4 * D) + cols[None, :]
        fn0 = tl.load(fbase + 0 * D, mask=mmask[:, None], other=0.0)
        acc, sq = _hc_row_stream(fn0, x0, acc, sq)
        fn1 = tl.load(fbase + 1 * D, mask=mmask[:, None], other=0.0)
        acc, sq = _hc_row_stream(fn1, x1, acc, sq)
        fn2 = tl.load(fbase + 2 * D, mask=mmask[:, None], other=0.0)
        acc, sq = _hc_row_stream(fn2, x2, acc, sq)
        fn3 = tl.load(fbase + 3 * D, mask=mmask[:, None], other=0.0)
        acc, sq = _hc_row_stream(fn3, x3, acc, sq)

        vb = (pr0 * x0 + pr1 * x1 + pr2 * x2 + pr3 * x3).to(tl.bfloat16)
        tl.store(vb_row + cols, vb)
        vf = vb.to(tl.float32)
        csq += tl.sum(vf * vf, axis=0)

    rstd = 1.0 / tl.sqrt_rn(sq / (4 * D) + eps_norm)
    acc_norm = acc * rstd
    j = tl.arange(0, 4)
    k = tl.arange(0, 16)
    m_pre = tl.sum(tl.where(mix[:, None] == j[None, :], acc_norm[:, None], 0.0), axis=0)
    m_post = tl.sum(tl.where(mix[:, None] == (4 + j[None, :]), acc_norm[:, None], 0.0), axis=0)
    m_comb = tl.sum(tl.where(mix[:, None] == (8 + k[None, :]), acc_norm[:, None], 0.0), axis=0)
    s0 = tl.load(scale_ptr + 0)
    s1 = tl.load(scale_ptr + 1)
    s2 = tl.load(scale_ptr + 2)
    pre = tl.sigmoid(m_pre * s0 + tl.load(base_ptr + j)) + hc_eps
    post = 2.0 * tl.sigmoid(m_post * s1 + tl.load(base_ptr + 4 + j))
    comb = tl.reshape(m_comb * s2 + tl.load(base_ptr + 8 + k), (4, 4))
    comb = tl.exp(comb - tl.max(comb, axis=1)[:, None])
    comb = comb / tl.sum(comb, axis=1)[:, None] + hc_eps
    comb = comb / (tl.sum(comb, axis=0)[None, :] + hc_eps)
    for _ in tl.static_range(ITERS - 1):
        comb = comb / (tl.sum(comb, axis=1)[:, None] + hc_eps)
        comb = comb / (tl.sum(comb, axis=0)[None, :] + hc_eps)
    tl.store(pre_out + row * 4 + j, pre)
    tl.store(post_out + row * 4 + j, post)
    tl.store(comb_out + row * 16 + k, tl.reshape(comb, (16,)))

    rstd_c = 1.0 / tl.sqrt_rn(csq / D + eps_norm)
    q_row = q_ptr + row * D
    qs_row = qs_ptr + row * (D // 32)
    for ch in range(0, D // BLOCK_D):
        cols = ch * BLOCK_D + offs
        x = tl.load(vb_row + cols).to(tl.float32)
        w = tl.load(w_ptr + cols).to(tl.float32)
        y = ((x * rstd_c) * w).to(tl.bfloat16)
        tl.store(vb_row + cols, y)
        if QUANT:
            codes, exps = _block32_cast(tl.reshape(y.to(tl.float32), (BLOCK_D // 32, 32)), fp8_max_inv)
            tl.store(q_row + cols, tl.reshape(codes, (BLOCK_D,)))
            tl.store(qs_row + ch * (BLOCK_D // 32) + tl.arange(0, BLOCK_D // 32), exps)
        if QUANT128:  # M9: vLLM MoE's per-token 128-group cast (replaces _per_token_group_quant_fp8_ue8m0)
            c128, s128 = _group128_cast(tl.reshape(y.to(tl.float32), (BLOCK_D // 128, 128)), q128_eps)
            tl.store(q128_ptr + row * D + cols, tl.reshape(c128, (BLOCK_D,)))
            tl.store(qs128_ptr + row * (D // 128) + ch * (BLOCK_D // 128) + tl.arange(0, BLOCK_D // 128), s128)

    gdc_launch_dependents()


HC_BLOCK_D = 64
HC_FUSED_BLOCK_D = 256
HC_FUSED_MIN_ROWS = 32
HC_FUSED_MAX_ROWS = 256
HC_BLOCK_R = 16
HC_BLOCK_B = 512
HC_ROWS = 16  # rows up to this use the per-row kernel A
HC_ROWS_BLOCK_D = 64
# The prenorm mixes product of kernel A above HC_ROWS rows: "ieee" FP32 on the CUDA cores (default), or "tf32" on the
# tensor cores (RESIN_M_HC_TF32=1), as vLLM's tf32_hc_prenorm_gemm computes it (models/deepseek_v41/nvidia/ops/mhc.py)
HC_PRECISION = "ieee"


def hc_precision() -> str:
    import os

    return "tf32" if os.environ.get("RESIN_M_HC_TF32") == "1" else HC_PRECISION


class _HcKnobs(NamedTuple):
    """hc_transition's environment-selected tactics for one hidden width (resolved exactly as it reads them)."""

    fused_min: int
    fused_max: int
    fused_block_d: int
    fused_warps: int
    block_d: int
    block_b: int
    large_min: int
    a_warps: int
    b_warps: int
    lazy_fn: bool
    large_enabled: bool
    precision: str
    pdl: bool | None  # None: _launch_hc reads RESIN_M_HC_PDL per launch (the pre-M10 behavior)
    # M9 (RESIN_M_HC_QUANT128): largest row count that writes the 128-group cast. The fused HC kernel is one CTA per
    # row; up to 128 rows it is one wave on H200's 132 SMs whatever the cast does to its occupancy (b=16 verify is
    # 96 rows). Above that the cast's extra registers can add a second wave (sm89 probe: +6.5 % at 192 rows).
    quant128_max: int = 128


def _read_hc_knobs(dim: int, *, resolve_pdl: bool = False) -> _HcKnobs:
    env = os.environ
    block_d = int(env.get("RESIN_M_HC_BLOCK_D", str(HC_BLOCK_D)) or HC_BLOCK_D)
    if dim % block_d != 0:
        block_d = HC_BLOCK_D
    block_b = int(env.get("RESIN_M_HC_BLOCK_B", str(HC_BLOCK_B)) or HC_BLOCK_B)
    if dim % block_b != 0:
        block_b = HC_BLOCK_B
    return _HcKnobs(
        fused_min=int(env.get("RESIN_M_HC_FUSED_MIN_ROWS", str(HC_FUSED_MIN_ROWS))),
        fused_max=int(env.get("RESIN_M_HC_FUSED_MAX_ROWS", str(HC_FUSED_MAX_ROWS))),
        fused_block_d=int(env.get("RESIN_M_HC_FUSED_BLOCK_D", str(HC_FUSED_BLOCK_D))),
        fused_warps=int(env.get("RESIN_M_HC_FUSED_WARPS", "8")),
        block_d=block_d,
        block_b=block_b,
        large_min=int(env.get("RESIN_M_HC_LARGE_MIN_ROWS", "512") or 512),
        a_warps=int(env.get("RESIN_M_HC_A_WARPS", "4") or 4),
        b_warps=int(env.get("RESIN_M_HC_B_WARPS", "2") or 2),
        lazy_fn=env.get("RESIN_M_HC_LAZY_FN", "1" if block_d >= 128 else "0") == "1",
        large_enabled=env.get("RESIN_M_HC_LARGE", "1") != "0",
        precision=hc_precision(),
        pdl=_hc_pdl_enabled() if resolve_pdl else None,
        quant128_max=int(env.get("RESIN_M_HC_QUANT128_MAX_ROWS", "128") or 128),
    )


@cache
def _cached_hc_knobs(dim: int) -> _HcKnobs:
    """RESIN_M_HC_HOST_FAST: once per process and width (tests: _cached_hc_knobs.cache_clear() after setenv)."""
    return _read_hc_knobs(dim, resolve_pdl=True)


def hc_knobs(dim: int) -> _HcKnobs:
    return _cached_hc_knobs(dim) if flag("hc_host_fast") else _read_hc_knobs(dim)


def _carve_f32(device, *shapes: tuple[int, ...]) -> tuple[torch.Tensor, ...]:
    """Contiguous FP32 tensors of `shapes` carved from one allocation, each start 512-byte aligned (TMA/vector loads)."""
    sizes = [math.prod(shape) for shape in shapes]
    starts, total = [], 0
    for size in sizes:
        starts.append(total)
        total += -(-size // 128) * 128
    storage = torch.empty(max(total, 1), dtype=torch.float32, device=device)
    return tuple(
        storage.narrow(0, start, size).view(shape) for start, size, shape in zip(starts, sizes, shapes, strict=True)
    )


GROUP128 = 128  # vllm_moe.GROUP_SIZE
GROUP128_EPS = 1e-10  # vllm_moe.per_token_group_quant_fp8's default eps


def _quant128_wanted(requested: bool, rows: int, dim: int, block: int, knobs: _HcKnobs) -> bool:
    """M9: write the 128-group cast in this launch (requested by the caller, flag on, decode-sized rows, and the
    kernel's column block holds whole 128-column groups)."""
    return bool(requested and flag("hc_quant128") and 0 < rows <= knobs.quant128_max
                and dim % GROUP128 == 0 and block % GROUP128 == 0)


def _group128_buffers(rows: int, dim: int, device) -> tuple[torch.Tensor, torch.Tensor]:
    """(E4M3 codes [rows, dim], FP32 scales [rows, dim / 128]): per_token_group_quant_fp8's output layout."""
    return (torch.empty((rows, dim), dtype=torch.float8_e4m3fn, device=device),
            torch.empty((rows, dim // GROUP128), dtype=torch.float32, device=device))


def hc_transition(output, residual, post, comb, pre_shift, fn, scale, base, norm_weight, *, norm_eps, hc_eps,
                  iters, quant=False, quant128=False, out_val=None, out_res=None, out_pre=None, out_post=None,
                  out_comb=None):
    """Fused transition. output [..., D] bf16, hc.FfnParts, or None (fresh: residual is already materialized); residual
    [..., 4, D] bf16; post [..., 4], comb [..., 4, 4], pre_shift [..., 4] FP32. Returns (value [..., D] bf16,
    new residual, pre, post, comb). quant (lane KF): kernel B also writes value's block-32 cast, attached to the
    returned value (attach_block32), bytes equal to act_quant(value, 32, "ue8m0"). quant128 (M9, RESIN_M_HC_QUANT128;
    the caller passes it for an MoE layer's FFN input): the kernel that normalizes value also writes vLLM's per-token
    128-group cast, attached to value (attach_group128), bytes equal to vllm_moe.per_token_group_quant_fp8(value)."""
    from resin_models_cuda.deepseek_v41.hc import FfnParts

    hc, dim = residual.shape[-2:]
    assert hc == 4 and dim % HC_BLOCK_D == 0 and dim % HC_BLOCK_B == 0
    lead = residual.shape[:-2]
    # Lane KF (RESIN_KF_MOE_EPILOGUE): an MoE output still in its two parts is summed in kernel A.
    parts = output if isinstance(output, FfnParts) else None
    if parts is not None:
        output = parts.routed
    rows = residual.numel() // (hc * dim)
    nmix = fn.shape[0]
    device = residual.device
    has_post = output is not None
    res = residual.reshape(rows, hc, dim)
    if not res.is_contiguous():
        res = res.contiguous()
    new_res = (out_res.reshape(rows, hc, dim) if out_res is not None else torch.empty_like(res)) if has_post else res
    value = out_val.reshape(rows, dim) if out_val is not None else torch.empty((rows, dim), dtype=torch.bfloat16, device=device)
    # One environment resolution per call (or per process under RESIN_M_HC_HOST_FAST).
    fast = flag("hc_host_fast")
    knobs = hc_knobs(dim)
    if out_pre is not None and out_post is not None and out_comb is not None:
        pre_new = out_pre.reshape(rows, 4)
        post_new = out_post.reshape(rows, 4)
        comb_new = out_comb.reshape(rows, 4, 4)
    elif fast:
        pre_new, post_new, comb_new = _carve_f32(device, (rows, 4), (rows, 4), (rows, 4, 4))
    else:
        pre_new = torch.empty((rows, 4), dtype=torch.float32, device=device)
        post_new = torch.empty((rows, 4), dtype=torch.float32, device=device)
        comb_new = torch.empty((rows, 4, 4), dtype=torch.float32, device=device)

    allow_attach = not (out_val is not None and value.is_inference())
    fused_min, fused_max = knobs.fused_min, knobs.fused_max
    if flag("hc_fused") and fused_min <= rows <= fused_max and dim % HC_FUSED_BLOCK_D == 0:
        out_t = output.reshape(rows, dim).contiguous() if has_post else value
        shared_t = parts.shared.reshape(rows, dim).contiguous() if parts is not None else value
        quant_f = bool(quant and rows > 0 and allow_attach)
        codes_f = torch.empty((rows, dim), dtype=torch.uint8, device=device) if quant_f else value
        scales_f = torch.empty((rows, dim // 32), dtype=torch.uint8, device=device) if quant_f else value
        fused_bd, fused_warps = knobs.fused_block_d, knobs.fused_warps
        q128 = allow_attach and _quant128_wanted(quant128, rows, dim, fused_bd, knobs)
        codes128, scales128 = _group128_buffers(rows, dim, device) if q128 else (value, value)
        _launch(
            _hc_transition_fused, (rows,),
            out_t, shared_t, res,
            post.reshape(rows, 4).contiguous() if has_post else pre_new,
            comb.reshape(rows, 16).contiguous() if has_post else comb_new,
            pre_shift.reshape(rows, 4).contiguous(), fn, norm_weight, scale, base,
            new_res, value, pre_new, post_new, comb_new, codes_f, scales_f, codes128, scales128,
            rows, float(norm_eps), float(hc_eps), _FP8_MAX_INV, GROUP128_EPS,
            D=dim, HAS_POST=has_post, NMIX=nmix, NMIX_P2=32,
            BLOCK_D=fused_bd, ITERS=iters, HAS_SHARED=parts is not None, QUANT=quant_f, QUANT128=q128,
            num_warps=fused_warps,
        )
        value = value.view(*lead, dim)
        if quant_f:
            attach_block32(value, codes_f, scales_f)
        elif out_val is not None:
            _BLOCK32.pop(value.data_ptr(), None)
        if q128:
            attach_group128(value, codes128, scales128)
        elif out_val is not None:
            _GROUP128.pop(value.data_ptr(), None)
        return (
            value,
            new_res.view(*lead, hc, dim),
            pre_new.view(*lead, 4),
            post_new.view(*lead, 4),
            comb_new.view(*lead, 4, 4),
        )

    hc_block_d, hc_block_b = knobs.block_d, knobs.block_b
    hc_a_warps, hc_b_warps, lazy_fn = knobs.a_warps, knobs.b_warps, knobs.lazy_fn
    precision, pdl = knobs.precision, knobs.pdl

    large = rows >= knobs.large_min and precision == "tf32" and knobs.large_enabled
    if large:
        import deep_gemm

        chunks = 16
        chunks_csq = dim // hc_block_b
        pmix_stride = nmix
        pmix_shape = (chunks, rows, nmix)
    else:
        chunks = dim // hc_block_d
        chunks_csq = chunks
        pmix_stride = 32
        pmix_shape = (chunks, rows, 32)
    if fast:
        pmix, psq, pcsq = _carve_f32(device, pmix_shape, (chunks, rows), (chunks_csq, rows))
    else:
        pmix = torch.empty(pmix_shape, dtype=torch.float32, device=device)
        psq = torch.empty((chunks, rows), dtype=torch.float32, device=device)
        pcsq = torch.empty((chunks_csq, rows), dtype=torch.float32, device=device)
    # pre_new/post_new/comb_new allocated above (shared with fused path).
    # RESIN_M_HC_TF32: the tiled kernel A with the mixes product on TF32 tensor cores at every row count (faster than
    # the per-row kernel from 6 rows up: 13.0 against 13.4 us at 6, 23.5 against 52.9 at 96; runs/k3-many-rows-1204b)
    small = 0 < rows <= HC_ROWS and precision != "tf32"
    shared = parts.shared.reshape(rows, dim).contiguous() if parts is not None else value
    if small:
        out = output.reshape(rows, dim).contiguous() if has_post else value
        _launch_hc(
            _hc_transition_a_rows, (chunks,),
            out, shared, res, post.reshape(rows, 4).contiguous() if has_post else pre_new,
            comb.reshape(rows, 16).contiguous() if has_post else comb_new,
            pre_shift.reshape(rows, 4).contiguous(), fn, new_res, value, pmix, psq, pcsq,
            rows, D=dim, HAS_POST=has_post, NMIX=nmix, NMIX_P2=32, BLOCK_D=hc_block_d, HAS_SHARED=parts is not None,
            num_warps=4, pdl=pdl,
        )
    elif large:
        out = output.reshape(rows, dim) if has_post else value
        if parts is not None:
            out = out.contiguous()
        _launch_hc(
            _hc_expand_collapse_large, (rows, chunks_csq),
            out, shared, res, post.reshape(rows, 4).contiguous() if has_post else pre_new,
            comb.reshape(rows, 16).contiguous() if has_post else comb_new,
            pre_shift.reshape(rows, 4).contiguous(), new_res, value, pcsq,
            rows, D=dim, HAS_POST=has_post, BLOCK=hc_block_b, HAS_SHARED=parts is not None, num_warps=4, pdl=pdl,
        )
        deep_gemm.tf32_hc_prenorm_gemm(new_res.view(rows, hc * dim), fn, pmix, psq, chunks)
    elif rows:
        out = output.reshape(rows, dim) if has_post else value
        if parts is not None:
            out = out.contiguous()
        block_r = 32 if rows >= 64 else HC_BLOCK_R
        _launch_hc(
            _hc_transition_a, (chunks, triton.cdiv(rows, block_r)),
            out, shared, res, post.reshape(rows, 4).contiguous() if has_post else pre_new,
            comb.reshape(rows, 16).contiguous() if has_post else comb_new,
            pre_shift.reshape(rows, 4).contiguous(), fn, new_res, value, pmix, psq, pcsq,
            rows, D=dim, HAS_POST=has_post, NMIX=nmix, NMIX_P2=32, BLOCK_R=block_r, BLOCK_D=hc_block_d,
            HAS_SHARED=parts is not None, PREC=precision, LAZY_FN=lazy_fn, num_warps=hc_a_warps, pdl=pdl,
        )
    # At rows > 64 without fp8_many_rows, downstream projections use BF16 (Humming / cuBLASLt), so skip unused FP8 writes.
    quant = quant and rows > 0 and allow_attach and (rows <= 64 or flag("fp8_many_rows"))
    codes = torch.empty((rows, dim), dtype=torch.uint8, device=device) if quant else value
    scales = torch.empty((rows, dim // 32), dtype=torch.uint8, device=device) if quant else value
    q128 = allow_attach and _quant128_wanted(quant128, rows, dim, hc_block_b, knobs)
    codes128, scales128 = _group128_buffers(rows, dim, device) if q128 else (value, value)
    if rows:
        _launch_hc(
            _hc_transition_b, (rows, dim // hc_block_b),
            value, norm_weight, pmix, psq, pcsq, scale, base, pre_new, post_new, comb_new, codes, scales,
            codes128, scales128,
            rows, chunks, chunks_csq, float(norm_eps), float(hc_eps), _FP8_MAX_INV, GROUP128_EPS,
            D=dim, PMIX_STRIDE=pmix_stride, NCH_P2=max(2, triton.next_power_of_2(chunks)),
            NCH_CSQ_P2=max(2, triton.next_power_of_2(chunks_csq)), ITERS=iters, BLOCK=hc_block_b,
            QUANT=quant, QUANT128=q128, num_warps=hc_b_warps, pdl=pdl,
        )
    value = value.view(*lead, dim)
    if quant:
        attach_block32(value, codes, scales)
    elif out_val is not None:
        _BLOCK32.pop(value.data_ptr(), None)
    if q128:
        attach_group128(value, codes128, scales128)
    elif out_val is not None:
        _GROUP128.pop(value.data_ptr(), None)
    return (
        value,
        new_res.view(*lead, hc, dim),
        pre_new.view(*lead, 4),
        post_new.view(*lead, 4),
        comb_new.view(*lead, 4, 4),
    )


# ----------------------------------------------------------------------------------------------------------------
# Lane KF: block-32 casts attached to the BF16 activation they were computed from. A producer kernel that already
# holds a row in registers (HC transition B) writes the cast the next TileLang projection needs; that projection
# (hopper.fp8_block32_linear) looks it up instead of launching act_quant. The record is found again from any
# contiguous view of the same rows, and only while the producer's tensor is alive and unmodified (same storage
# address and size, same version counter), so a later tensor at a reused address or an in-place update never
# matches. Lookups happen while Python runs (eager or during graph capture), never inside a replay.

_BLOCK32: dict[int, tuple] = {}


def _tensor_version(value: torch.Tensor) -> int | None:
    """Version counter for normal tensors, or None under torch.inference_mode() where versions are not tracked."""
    return None if value.is_inference() else value._version


def attach_block32(value: torch.Tensor, codes: torch.Tensor, scales: torch.Tensor) -> None:
    """Record value's block-32 cast: codes [rows, K] uint8 E4M3 bytes, scales [rows, K / 32] uint8 UE8M0 bytes."""
    import weakref

    for key in [key for key, entry in _BLOCK32.items() if entry[0]() is None]:
        del _BLOCK32[key]
    _BLOCK32[value.data_ptr()] = (weakref.ref(value), value.numel(), _tensor_version(value), codes, scales)


def attached_block32(value: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor] | None:
    """(codes, scales) attached to these exact rows of value ([..., K], contiguous), or None."""
    entry = _BLOCK32.get(value.data_ptr())
    if entry is None or not value.is_contiguous():
        return None
    source, numel, version, codes, scales = entry
    if source() is None or numel != value.numel() or version != _tensor_version(value):
        return None
    return codes, scales


# M9 (RESIN_M_HC_QUANT128): vLLM MoE's per-token 128-group FP8 cast attached to the HC value it was computed from,
# under the same identity rules as the block-32 records above (address, size, version counter, liveness).
_GROUP128: dict[int, tuple] = {}


def attach_group128(value: torch.Tensor, codes: torch.Tensor, scales: torch.Tensor) -> None:
    """Record value's 128-group cast: codes [rows, K] float8_e4m3fn, scales [rows, K / 128] FP32 powers of two."""
    import weakref

    for key in [key for key, entry in _GROUP128.items() if entry[0]() is None]:
        del _GROUP128[key]
    _GROUP128[value.data_ptr()] = (weakref.ref(value), value.numel(), _tensor_version(value), codes, scales)


def attached_group128(value: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor] | None:
    """(codes, scales) attached to these exact rows of value ([rows, K], contiguous), or None.

    Single-consumer lookup: pops the entry on a match so a subsequent call (including on an
    inference-mode tensor mutated in-place after MoE consumption) can never observe stale codes.
    """
    ptr = value.data_ptr()
    entry = _GROUP128.get(ptr)
    if entry is None or not value.is_contiguous():
        return None
    source, numel, version, codes, scales = entry
    if source() is None or numel != value.numel() or version != _tensor_version(value):
        return None
    _GROUP128.pop(ptr, None)
    return codes, scales


# ----------------------------------------------------------------------------------------------------------------
# libdevice: accurate exp for the shared-expert SwiGLU below.

try:
    from triton.language.extra import libdevice as _libdevice
except Exception:  # noqa: BLE001
    from triton.language.extra.cuda import libdevice as _libdevice


# ----------------------------------------------------------------------------------------------------------------
# MoE input preparation (hopper.w4a16_moe): clone + block-32 UE8M0 FP8 fake quantization (bit-identical to the
# checkpoint's TileLang act_quant(inplace=True): amax clamped to 1e-4, scale = 2^ceil(log2(amax * (1/448))) by
# exponent bits, RNE e4m3 cast of the clamped quotient) + global->local expert id remap with zeroed foreign weights.
# One launch instead of ~10.

_FP8_MAX_INV = 1.0 / 448.0


@triton.jit
def _moe_prep(
    x_ptr, ids_ptr, w_ptr, xq_ptr, lid_ptr, lw_ptr, start, local, fp8_max_inv,
    D: tl.constexpr, TOPK: tl.constexpr, TOPK_P2: tl.constexpr, QUANT: tl.constexpr, CHUNK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    chunk = tl.program_id(1)
    gdc_wait()
    blocks = tl.arange(0, CHUNK // 32)
    lanes = tl.arange(0, 32)
    offs = row * D + chunk * CHUNK + blocks[:, None] * 32 + lanes[None, :]
    x = tl.load(x_ptr + offs).to(tl.float32)
    if QUANT:
        amax = tl.maximum(tl.max(tl.abs(x), axis=1), 1e-4)
        bits = (amax * fp8_max_inv).to(tl.uint32, bitcast=True)
        exp = ((bits >> 23) & 0xFF).to(tl.int32) - 127 + tl.where((bits & 0x7FFFFF) != 0, 1, 0)
        scale = ((exp + 127) << 23).to(tl.float32, bitcast=True)
        q = tl.clamp(x / scale[:, None], -448.0, 448.0).to(tl.float8e4nv).to(tl.float32)
        x = q * scale[:, None]
    tl.store(xq_ptr + offs, x.to(tl.bfloat16))
    if chunk == 0:
        k = tl.arange(0, TOPK_P2)
        km = k < TOPK
        ids = tl.load(ids_ptr + row * TOPK + k, mask=km, other=0).to(tl.int32) - start
        owned = (ids >= 0) & (ids < local)
        w = tl.load(w_ptr + row * TOPK + k, mask=km, other=0.0).to(tl.float32)
        tl.store(lid_ptr + row * TOPK + k, tl.where(owned, ids, local), mask=km)
        tl.store(lw_ptr + row * TOPK + k, tl.where(owned, w, 0.0), mask=km)
    gdc_launch_dependents()


MOE_PREP_CHUNK = 1024


def moe_prep(hidden, indices, weights, *, start, local, quantize=True):
    """-> (x [rows, D] bf16 fake-quantized, local ids [rows, k] int32 (foreign -> `local`), weights [rows, k] FP32
    zeroed for foreign experts)."""
    rows, dim = hidden.shape
    topk = indices.shape[-1]
    x = hidden.contiguous()
    xq = torch.empty((rows, dim), dtype=torch.bfloat16, device=hidden.device)
    lid = torch.empty((rows, topk), dtype=torch.int32, device=hidden.device)
    lw = torch.empty((rows, topk), dtype=torch.float32, device=hidden.device)
    if rows:
        _launch(_moe_prep, (rows, dim // MOE_PREP_CHUNK), x, indices.contiguous(), weights.contiguous(), xq, lid,
                lw, int(start), int(local), _FP8_MAX_INV, D=dim, TOPK=topk, TOPK_P2=triton.next_power_of_2(topk),
                QUANT=quantize, CHUNK=MOE_PREP_CHUNK, num_warps=4)
    return xq, lid, lw


# ----------------------------------------------------------------------------------------------------------------
# Shared expert SwiGLU on the merged [gate | up] projection output: bf16(silu(clamp(g, max=L)) * clamp(u, -L, L)).


@triton.jit
def _swiglu(gu_ptr, out_ptr, limit, stride_in, I: tl.constexpr, BLOCK: tl.constexpr, CLAMP: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    gdc_wait()
    g = tl.load(gu_ptr + row * stride_in + cols).to(tl.float32)
    u = tl.load(gu_ptr + row * stride_in + I + cols).to(tl.float32)
    gdc_launch_dependents()
    if CLAMP:
        g = tl.minimum(g, limit)
        u = tl.minimum(tl.maximum(u, -limit), limit)
    silu = g / (1.0 + _libdevice.exp(-g))
    tl.store(out_ptr + row * I + cols, (silu * u).to(tl.bfloat16))


def swiglu(gate_up, limit):
    shape = gate_up.shape
    width = shape[-1] // 2
    flat = gate_up.reshape(-1, shape[-1])
    rows = flat.shape[0]
    out = torch.empty((rows, width), dtype=torch.bfloat16, device=gate_up.device)
    block = 256 if width % 256 == 0 else (128 if width % 128 == 0 else 64)
    assert width % block == 0 and flat.stride(-1) == 1
    if rows:
        _launch(_swiglu, (rows, width // block), flat, out, float(limit or 0.0), flat.stride(0), I=width,
                BLOCK=block, CLAMP=bool(limit), num_warps=4, enable_fp_fusion=False)
    return out.view(*shape[:-1], width)


# ----------------------------------------------------------------------------------------------------------------
# Attention glue around the sm90 sparse-attention stand-in (hopper_fused_attention):
#   rope_query:   q = contiguous copy of the projected query with RoPE on each head's last 64 features
#                 (replaces clone + ~12 torch ops of rope_tail);
#   rope_inverse: in-place inverse RoPE on the attention output tails;
#   sparse_index: one launch for the window + extra index rows (base offsets, -1 masking, concatenation and the
#                 128-multiple padding FlashMLA's sm90 kernel needs).
# Semantics are rope_tail's: (real, imag) adjacent pairs, FP32 complex multiply, rounded back to BF16.


@triton.jit
def _rope_rows(
    src_ptr, dst_ptr, pos_ptr, cs_ptr, src_stride, dst_stride, INVERSE: tl.constexpr,
    DIM: tl.constexpr, COPY: tl.constexpr, BLOCK_H: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    heads = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
    col = tl.arange(0, DIM)
    t = col - (DIM - 64)
    tail = t >= 0
    partner = tl.where(tail, (DIM - 64) + (t ^ 1), col)
    pair = tl.where(tail, t // 2, 0)
    odd = (t & 1) == 1
    gdc_wait()
    pos = tl.load(pos_ptr + row).to(tl.int64)
    cos = tl.load(cs_ptr + pos * 64 + pair)
    sin = tl.load(cs_ptr + pos * 64 + 32 + pair)
    if INVERSE:
        sin = -sin
    src = src_ptr + row * src_stride + heads[:, None] * DIM
    x = tl.load(src + col[None, :])
    xp = tl.load(src + partner[None, :]).to(tl.float32)
    gdc_launch_dependents()
    xf = x.to(tl.float32)
    rot = tl.where(odd[None, :], xp * sin[None, :] + xf * cos[None, :], xf * cos[None, :] - xp * sin[None, :])
    out = tl.where(tail[None, :], rot.to(tl.bfloat16), x)
    dst = dst_ptr + row * dst_stride + heads[:, None] * DIM + col[None, :]
    if COPY:
        tl.store(dst, out)
    else:
        tl.store(dst, out, mask=tail[None, :])


def rope_query(query, positions, cos_sin, heads, dim):
    """query [..., heads, dim] or [..., heads*dim] (a view into a wider merged projection is fine) -> new contiguous
    [rows, heads, dim] with RoPE on each head's last 64 features."""
    flat = query.reshape(-1, heads * dim)
    if flat.stride(-1) != 1:
        flat = flat.contiguous()
    rows = flat.shape[0]
    out = torch.empty((rows, heads, dim), dtype=query.dtype, device=query.device)
    if rows:
        _launch(_rope_rows, (rows, heads // 8), flat, out, positions.reshape(-1), cos_sin, flat.stride(0),
                heads * dim, INVERSE=False, DIM=dim, COPY=True, BLOCK_H=8, num_warps=4, enable_fp_fusion=False)
    return out


def rope_inverse_(out, positions, cos_sin):
    rows, heads, dim = out.shape
    assert out.is_contiguous()
    if rows:
        _launch(_rope_rows, (rows, heads // 8), out, out, positions.reshape(-1), cos_sin, heads * dim, heads * dim,
                INVERSE=True, DIM=dim, COPY=False, BLOCK_H=8, num_warps=4, enable_fp_fusion=False)
    return out


@triton.jit
def _sparse_index(
    win_ptr, extra_ptr, out_ptr, rows, win_stride, extra_stride,
    WIDTH: tl.constexpr, EXTRA: tl.constexpr, TOTAL: tl.constexpr, BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    col = tl.arange(0, BLOCK)
    gdc_wait()
    in_win = col < WIDTH
    in_extra = (col >= WIDTH) & (col < WIDTH + EXTRA)
    w = tl.load(win_ptr + row * win_stride + col, mask=in_win, other=-1).to(tl.int32)
    e = tl.load(extra_ptr + row * extra_stride + (col - WIDTH), mask=in_extra, other=-1).to(tl.int32)
    base_w = row.to(tl.int32) * WIDTH + col
    base_e = rows * WIDTH + row.to(tl.int32) * EXTRA + (col - WIDTH)
    value = tl.where(in_win, tl.where(w >= 0, base_w, -1), tl.where(in_extra & (e >= 0), base_e, -1))
    gdc_launch_dependents()
    tl.store(out_ptr + row * TOTAL + col, value, mask=col < TOTAL)


def sparse_index(window, extra):
    """window [rows, W], extra [rows, X] or None (any int dtype, -1 = invalid) -> int32 [rows, pad128(W + X)] indices
    into cat(window rows, extra rows)."""
    window = window if window.stride(-1) == 1 else window.contiguous()
    extra = extra if extra is None or extra.stride(-1) == 1 else extra.contiguous()
    rows, width = window.shape
    extra_width = 0 if extra is None else extra.shape[1]
    total = width + extra_width
    total += -total % 128
    out = torch.empty((rows, total), dtype=torch.int32, device=window.device)
    if rows:
        src_extra = window if extra is None else extra
        _launch(_sparse_index, (rows,), window, src_extra, out, rows, window.stride(0), src_extra.stride(0),
                WIDTH=width, EXTRA=extra_width, TOTAL=total, BLOCK=triton.next_power_of_2(total), num_warps=4)
    return out
