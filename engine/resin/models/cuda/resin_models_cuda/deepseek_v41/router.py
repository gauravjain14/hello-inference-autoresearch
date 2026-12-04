"""Batch-invariant FP32 router (Gate.forward on sm90): one path for decode, prefill and mixed steps.

    logits  = hidden @ weight^T / temperature          FP32 accumulation of BF16 x BF16 products
    scores  = sqrt(softplus(logits))
    indices = top-k of scores + bias                    (image tokens use the image bias instead of bias)
    weights = scores[indices] / sum(scores[indices]) * route_scale

A token's routing is a function of its own hidden state only: the weights and indices are bit-identical whatever
other rows share the call, however many there are and however the call is padded, and from run to run. Decode
(captured graphs at batch buckets), prefill (FFN regions at token buckets), mixed steps and context-parallel
segments of a chunk therefore route the same token the same way. A GEMM library cannot promise this: it picks its
kernel, tile and split-K by M, and each choice sums a row's products in a different order.

How the arithmetic is pinned:
* A product of two BF16 values is exact in FP32, so every rounding happens in the additions, and their order alone
  decides the result. (FMA contraction is therefore immaterial.)
* The logit of (row, expert) is the sum of DIM / CHUNK chunk sums, added in chunk order, and each chunk sum is the
  same in-register reduction of CHUNK products. No split-K, tile size, kernel variant or instruction choice
  depends on the row count.
* Both kernels are compiled once for every row count (row counts are not specialized). The logit kernel holds a
  weight tile [BLOCK_E, CHUNK] in registers and runs every row through the same loop body; the row count only
  decides how many row blocks the grid has and how many rows each program loops over.
* The select kernel handles one row per program with a fixed configuration.

Accuracy: FP32 accumulation without tensor cores or TF32, in a blocked order (CHUNK-wide in-register trees, then
DIM / CHUNK sequential additions), which bounds the summation error more tightly than one sequential sum over DIM.
softplus, exp, log1p, sqrt and the divisions are the IEEE-accurate versions torch uses.
"""

import torch
import triton
import triton.language as tl

from resin_models_cuda.deepseek_v41.lane_m import (
    _launch,
    gdc_launch_dependents,
    gdc_wait,
    pdl_enabled,
)

try:
    from triton.language.extra import libdevice
except ImportError:  # older Triton
    from triton.language.extra.cuda import libdevice

# Fixed for every row count: changing any of these changes the summation order (and so the routing bits).
BLOCK_E = 16  # experts per logit program
CHUNK = 512  # hidden dimensions per logit program; logits add DIM / CHUNK chunk sums in order
SELECT_WARPS = 4
# Scheduling only (rows per logit program): every row runs the same loop body, so this never changes a result.
SMALL_ROWS, LARGE_ROWS, LARGE_FROM = 16, 64, 1024
# RESIN_M_ROUTER_DOT: the chunk sums from register-blocked FP32 dots. Fixed for every row count: DOT_K, the products a
# step's dot adds in order before it is added to the chunk's running sum (changing it changes the bits).
DOT_K = 32


@triton.jit(do_not_specialize=["rows", "rows_per_program"])
def _router_chunk_logits(
    x_ptr,
    w_ptr,
    chunk_ptr,
    rows,
    experts,
    rows_per_program,
    DIM: tl.constexpr,
    BLOCK_E: tl.constexpr,
    CHUNK: tl.constexpr,
    PDL: tl.constexpr,
):
    """chunk_ptr[c, r, e] = sum over the CHUNK hidden dimensions of chunk c of x[r, k] * w[e, k], for this
    program's BLOCK_E experts, chunk c and row block."""
    pid_e = tl.program_id(0)
    pid_c = tl.program_id(1)
    pid_r = tl.program_id(2)
    e = pid_e * BLOCK_E + tl.arange(0, BLOCK_E)
    emask = e < experts
    k = pid_c * CHUNK + tl.arange(0, CHUNK)
    # The weight tile does not depend on the predecessor kernel: load it before the PDL wait.
    w = tl.load(
        w_ptr + e.to(tl.int64)[:, None] * DIM + k[None, :],
        mask=emask[:, None],
        other=0.0,
    )
    w = w.to(tl.float32)
    if PDL:
        gdc_wait()
    first = pid_r * rows_per_program
    first64 = first.to(tl.int64)
    for i in range(0, tl.minimum(rows_per_program, rows - first)):
        r = first64 + i
        x = tl.load(x_ptr + r * DIM + k).to(tl.float32)
        logit = tl.sum(w * x[None, :], axis=1)
        tl.store(chunk_ptr + (pid_c * rows + r) * experts + e, logit, mask=emask)
    if PDL:
        gdc_launch_dependents()


@triton.jit(do_not_specialize=["rows"])
def _router_dot_logits(
    x_ptr,
    w_ptr,
    chunk_ptr,
    rows,
    experts,
    DIM: tl.constexpr,
    CHUNK: tl.constexpr,
    BLOCK_R: tl.constexpr,
    BLOCK_E: tl.constexpr,
    DOT_K: tl.constexpr,
    PDL: tl.constexpr,
):
    """RESIN_M_ROUTER_DOT: chunk_ptr[c, r, e], the same chunk sums as _router_chunk_logits, for a [BLOCK_R rows x
    BLOCK_E experts] tile per program: each DOT_K-wide step is an FP32 dot on the CUDA cores (input_precision "ieee":
    FMA, no tensor cores or TF32), whose products are added in k order into a fresh sum, and the chunk's sum adds
    the steps in order. A logit's arithmetic is the same whatever BLOCK_R, BLOCK_E, the row count or the row's
    position (the dot accumulates each output element on its own, in k order), so the router stays batch invariant;
    the block sizes are scheduling only. The weight tile is reused by BLOCK_R rows instead of one row at a time."""
    pid_e = tl.program_id(0)
    pid_c = tl.program_id(1)
    pid_r = tl.program_id(2)
    r = (pid_r * BLOCK_R + tl.arange(0, BLOCK_R)).to(tl.int64)
    e = pid_e * BLOCK_E + tl.arange(0, BLOCK_E)
    rmask = r < rows
    emask = e < experts
    if PDL:
        gdc_wait()
    acc = tl.zeros((BLOCK_R, BLOCK_E), dtype=tl.float32)
    for k0 in tl.static_range(0, CHUNK, DOT_K):
        k = pid_c * CHUNK + k0 + tl.arange(0, DOT_K)
        x = tl.load(x_ptr + r[:, None] * DIM + k[None, :], mask=rmask[:, None], other=0.0).to(tl.float32)
        w = tl.load(w_ptr + e.to(tl.int64)[None, :] * DIM + k[:, None], mask=emask[None, :], other=0.0).to(
            tl.float32
        )
        acc += tl.dot(x, w, input_precision="ieee")
    if PDL:
        gdc_launch_dependents()
    tl.store(
        chunk_ptr + (pid_c * rows + r[:, None]) * experts + e[None, :],
        acc,
        mask=rmask[:, None] & emask[None, :],
    )


def dot_blocks(rows: int) -> tuple[int, int]:
    """(BLOCK_R, BLOCK_E) of _router_dot_logits for a row count: scheduling only, never a result."""
    return (16, 32) if rows <= 32 else (32, 64)


@triton.jit(do_not_specialize=["rows", "image_token_id"])
def _router_select(
    chunk_ptr,
    bias_ptr,
    image_bias_ptr,
    ids_ptr,
    weights_ptr,
    indices_ptr,
    scores_ptr,
    rows,
    experts,
    image_token_id,
    temperature,
    route_scale,
    CHUNKS: tl.constexpr,
    E_P2: tl.constexpr,
    TOPK: tl.constexpr,
    TOPK_P2: tl.constexpr,
    NORMALIZE: tl.constexpr,
    IMAGE: tl.constexpr,
    SCORES: tl.constexpr,
    PDL: tl.constexpr,
):
    """One row: logits from the chunk sums (in chunk order), sqrt-softplus scores, biased top-k, normalization."""
    row = tl.program_id(0).to(tl.int64)
    e = tl.arange(0, E_P2)
    emask = e < experts
    bias = tl.load(bias_ptr + e, mask=emask, other=0.0)
    if PDL:
        gdc_wait()
    if IMAGE:
        image = tl.load(ids_ptr + row) == image_token_id
        bias = tl.where(image, tl.load(image_bias_ptr + e, mask=emask, other=0.0), bias)
    logits = tl.load(chunk_ptr + row * experts + e, mask=emask, other=0.0)
    for c in tl.static_range(1, CHUNKS):
        logits += tl.load(
            chunk_ptr + (c * rows + row) * experts + e, mask=emask, other=0.0
        )
    if PDL:
        gdc_launch_dependents()
    logits = tl.div_rn(logits, temperature)
    # torch.nn.functional.softplus (beta 1, threshold 20) and sqrt, with the same accurate libdevice functions.
    soft = tl.where(logits > 20.0, logits, libdevice.log1p(libdevice.exp(logits)))
    scores = tl.sqrt_rn(soft)
    biased = scores + bias
    if SCORES:
        tl.store(scores_ptr + row * experts + e, biased, mask=emask)
    # Selection key: NaN ranks highest (as in torch.topk) and -inf just above the -inf of padded and already chosen
    # lanes, so every pick is a distinct expert below `experts` even for a NaN or infinite row. Finite keys are the
    # biased scores themselves.
    key = tl.where(
        biased != biased, float("inf"), tl.maximum(biased, -3.4028234663852886e38)
    )
    key = tl.where(emask, key, float("-inf"))
    slot = tl.arange(0, TOPK_P2)
    chosen = tl.zeros((TOPK_P2,), dtype=tl.int32)
    chosen_w = tl.zeros((TOPK_P2,), dtype=tl.float32)
    for t in tl.static_range(TOPK):
        best = tl.argmax(key, axis=0)  # lowest index among equal maxima
        chosen = tl.where(slot == t, best.to(tl.int32), chosen)
        chosen_w = tl.where(
            slot == t, tl.sum(tl.where(e == best, scores, 0.0), axis=0), chosen_w
        )
        key = tl.where(e == best, float("-inf"), key)
    if NORMALIZE:
        chosen_w = tl.div_rn(chosen_w, tl.sum(chosen_w, axis=0) + 1e-20)
    tl.store(weights_ptr + row * TOPK + slot, chosen_w * route_scale, mask=slot < TOPK)
    tl.store(indices_ptr + row * TOPK + slot, chosen, mask=slot < TOPK)


def rows_per_program(rows: int) -> int:
    """Rows each logit program loops over. Scheduling only: a row's arithmetic is the same for any value."""
    return SMALL_ROWS if rows < LARGE_FROM else LARGE_ROWS


def route(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    *,
    topk: int,
    temperature: float,
    route_scale: float,
    normalize: bool,
    input_ids: torch.Tensor | None = None,
    image_bias: torch.Tensor | None = None,
    image_token_id: int = -1,
    selection_out: torch.Tensor | None = None,
    block_rows: int | None = None,
    gemm: bool = False,
    dot: bool | None = None,
    tc: bool | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Route ``hidden`` [rows, dim] with ``weight`` [experts, dim] and FP32 ``bias`` [experts].

    Rows whose ``input_ids`` equal ``image_token_id`` select with ``image_bias`` (when both are given).
    Returns (weights [rows, topk] FP32, indices [rows, topk] int32). ``selection_out`` (FP32 [rows, experts]), if
    given, receives the biased scores the top-k was taken from. ``block_rows`` overrides the rows per logit program
    (tests; it never changes a result). ``gemm`` (stack-1203, prompt rows) takes the logits from one BF16 GEMM
    accumulated in FP32 on the tensor cores instead: faster for many rows, not batch invariant. ``dot`` (default:
    RESIN_M_ROUTER_DOT) takes the chunk sums from _router_dot_logits: batch invariant, a different order inside each
    chunk than the default kernel. ``tc`` (default: RESIN_M_ROUTER_TC) takes the logits from one cuBLAS BF16 GEMM with
    FP32 output on the tensor cores, as vLLM does: deterministic, not batch invariant.
    """
    dim = hidden.shape[-1]
    x = hidden.reshape(-1, dim).contiguous()
    rows, experts = x.shape[0], weight.shape[0]
    if dim % CHUNK or weight.shape[1] != dim or not 0 < topk <= experts:
        raise ValueError(
            f"router shape: hidden {tuple(hidden.shape)}, weight {tuple(weight.shape)}, top-{topk}"
        )
    device = x.device
    weights = torch.empty((rows, topk), dtype=torch.float32, device=device)
    indices = torch.empty((rows, topk), dtype=torch.int32, device=device)
    scores = selection_out is not None
    if scores and (
        selection_out.shape != (rows, experts)
        or selection_out.dtype != torch.float32
        or not selection_out.is_contiguous()
    ):
        raise ValueError(
            f"router: selection_out must be contiguous FP32 {(rows, experts)}"
        )
    if not rows:
        return weights, indices
    image = input_ids is not None and image_bias is not None
    if image and input_ids.numel() != rows:
        raise ValueError(f"router: {input_ids.numel()} token ids for {rows} rows")
    if dot is None or tc is None:
        from resin_models_cuda.deepseek_v41.lane_m import flag

        dot = flag("router_dot") if dot is None else dot
        tc = flag("router_tc") if tc is None else tc
    tc = tc and not gemm
    chunks = 1 if gemm or tc else dim // CHUNK
    per_program = block_rows or rows_per_program(rows)
    pdl = pdl_enabled()
    if tc:
        # cuBLAS picks its kernel by shape: the same call gives the same bits (replay equals eager), not across M
        chunk_logits = torch.mm(x, weight.t(), out_dtype=torch.float32).unsqueeze(0)
    else:
        chunk_logits = torch.empty(
            (chunks, rows, experts), dtype=torch.float32, device=device
        )
    if tc:
        pass  # the logits are chunk_logits[0]
    elif gemm:
        import deep_gemm

        deep_gemm.bf16_gemm_nt(x, weight.contiguous(), chunk_logits[0])
    elif dot:
        block_r, block_e = dot_blocks(rows)
        _launch(
            _router_dot_logits,
            (triton.cdiv(experts, block_e), chunks, triton.cdiv(rows, block_r)),
            x,
            weight.contiguous(),
            chunk_logits,
            rows,
            experts,
            DIM=dim,
            CHUNK=CHUNK,
            BLOCK_R=block_r,
            BLOCK_E=block_e,
            DOT_K=DOT_K,
            PDL=pdl,
            num_warps=4,
        )
    else:
        _launch(
            _router_chunk_logits,
            (triton.cdiv(experts, BLOCK_E), chunks, triton.cdiv(rows, per_program)),
            x,
            weight.contiguous(),
            chunk_logits,
            rows,
            experts,
            per_program,
            DIM=dim,
            BLOCK_E=BLOCK_E,
            CHUNK=CHUNK,
            PDL=pdl,
            num_warps=4,
        )
    _launch(
        _router_select,
        (rows,),
        chunk_logits,
        bias,
        image_bias if image else bias,
        input_ids.reshape(-1).contiguous() if image else indices,
        weights,
        indices,
        selection_out if scores else weights,
        rows,
        experts,
        int(image_token_id),
        float(temperature),
        float(route_scale),
        CHUNKS=chunks,
        E_P2=triton.next_power_of_2(experts),
        TOPK=topk,
        TOPK_P2=triton.next_power_of_2(topk),
        NORMALIZE=normalize,
        IMAGE=image,
        SCORES=scores,
        PDL=pdl,
        num_warps=SELECT_WARPS,
    )
    return weights, indices
