# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#
# Ported from vLLM v0.33.0 (https://github.com/vllm-project/vllm, commit 4ba787ec9959e566d3b587a796dff07673324da5,
# as shipped in the image vllm/vllm-openai:v0.33.0). Each ported function names its source file. Humming
# (humming-kernels 0.1.19, Apache-2.0, https://github.com/vllm-project/humming) is called as a library, unmodified.
"""DeepSeek-V4.1 routed experts on Hopper as vLLM v0.33.0 runs them (selected with ARC_HOPPER_MOE=vllm).

vLLM v0.33.0 serving DeepSeek-V4.1-Flash on H200 with TP4 logs "Using 'HUMMING' Mxfp4 MoE backend", "Using indexed
gemm for humming moe", "Using HummingIndexedExperts", "Running checkpoint MXFP8 MoE activations as block FP8 (group 128)
on Hopper" and "DeepGEMM E8M0 enabled on current platform". Per MoE layer that is:

1. per_token_group_quant_fp8 (vLLM's prepare step): BF16 input -> FP8 e4m3 per token and 128 columns. With DeepGEMM's
   E8M0 mode on, the fp32 scale is amax / 448 rounded up to a power of two.
2. moe_align_block_size: the routes of local experts are grouped per expert and padded to the GEMM block size. Routes
   to other ranks' experts are ignored (vLLM's expert map with ignore_invalid_experts).
3. Humming indexed GEMM for w13 (FP8 activations x FP4 weights): Humming folds each 32-column UE8M0 weight scale into
   the FP4 -> FP8 weight expansion and keeps one power of two per expert outside. FP8 WGMMA partial sums are promoted
   into fp32 accumulators, times the input scale, at every 128-column group. Output BF16 [gate | up]. When the tuning
   entry uses stream-K and a tile's K range is split, each slice's partial is rounded to BF16 and the slices are added
   in BF16; with more than 3 slices the additions are atomic, so such outputs vary from run to run (in vLLM as well).
   deterministic=True is vLLM's VLLM_BATCH_INVARIANT=1 setting: Humming's batch-invariant tiles have no stream-K and
   one warp per K slice of a tile, so each output is a single fp32 accumulation in a fixed order.
4. Humming process_input: clamped SwiGLU (gate <= limit, |up| <= limit) in fp32, then FP8 e4m3 per 128 columns with an
   fp32 scale of amax / 448 (not rounded). Humming compiles its kernels with --use_fast_math.
5. Humming indexed GEMM for w2, same arithmetic, BF16 output per (token, routed expert).
6. moe_fused_mul_sum: fp32 sum over the token's local experts of routing weight x expert output.

Against the checkpoint recipe (MXFP8 with 32-column UE8M0 blocks, routing weight applied before w2), steps 1 and 4
quantize 128-column groups and the routing weight is applied after w2. Humming's weight preparation (transform.py,
process_fused_e8m0_scale) also limits each expert's UE8M0 exponent spread to 11: a group more than 2^11 below the
expert's largest scale is shifted down inside FP4, which drops low bits of that group.

The kernels are vLLM's (Humming, unmodified, through its Python API); steps 1, 2 and 6 are vLLM's own small ops,
re-implemented here in Triton because this engine does not build vLLM's extensions.

Comparison baseline: the engine runs deterministic=True by default (see deterministic()), and its vLLM counterpart is
vLLM run with VLLM_BATCH_INVARIANT=1 (kar/vllm_moe_ref.py --batch-invariant compares the two bit for bit).
deterministic=False, the measurement-only opt-out, corresponds to vLLM's default kernels (VLLM_BATCH_INVARIANT=0).
"""

from __future__ import annotations

import json
import math
import os
from contextlib import contextmanager
from dataclasses import dataclass

import torch
import triton
import triton.language as tl
from torch import nn

GROUP_SIZE = 128  # kFp8Dynamic128Sym: vLLM's Hopper activation group for checkpoint MXFP8 MoE activations
FP8_MAX = 448.0

# vllm/model_executor/layers/quantization/utils/humming/activation.py: _SILU_IMPL and _CLAMPED_SILU_IMPL. "a" is the
# first half of the w13 output (gate, checkpoint w1), "b" the second half (up, checkpoint w3).
_SILU_IMPL = "a / (1.f + expf(-a))"
_CLAMPED_SILU_IMPL = """[](float a, float b) {{
    const float gate = fminf(a, {limit});
    const float up = fmaxf(fminf(b, {limit}), -{limit});
    const float activated_gate = gate / (1.f + expf(-{alpha} * gate));
    return activated_gate * (up + {beta});
}}(a, b)"""


def humming_activation(swiglu_limit) -> dict:
    """get_humming_activation(MoEActivation.SILU, ...) as vLLM calls it for a model's swiglu_limit: the clamped SwiGLU
    (alpha 1, beta 0) when there is a limit, SiLU(gate) * up when there is none (0 or None, as the checkpoint's
    Expert treats 0)."""
    if not swiglu_limit:
        return {"activation_type": "binary_split", "activation_impl": f"({_SILU_IMPL}) * b"}
    limit = f"({float(swiglu_limit)}f)"
    return {"activation_type": "binary_split",
            "activation_impl": _CLAMPED_SILU_IMPL.format(limit=limit, alpha="(1.0f)", beta="(0.0f)")}


def selected() -> bool:
    """ARC_HOPPER_MOE=vllm selects this backend for sm90 FP4 experts (default off)."""
    return os.environ.get("ARC_HOPPER_MOE") == "vllm"


def deterministic() -> bool:
    """Whether the engine runs this backend with Humming's batch-invariant kernels (vLLM's VLLM_BATCH_INVARIANT=1):
    the default. ARC_HOPPER_MOE_DETERMINISTIC=0 selects vLLM's default stream-K kernels, for measurement only: their
    atomic split-K additions make outputs vary between runs, and the runner checks every decode-graph capture's replay
    against eager under torch.equal (resin.backend.cuda.graphs). The runner agrees on this value across ranks
    (cuda.rank_invariant_settings, its single agreement). VllmHummingExperts itself defaults to vLLM's kernels; the
    engine passes this value."""
    return os.environ.get("ARC_HOPPER_MOE_DETERMINISTIC", "1") != "0"


def ordered() -> bool:
    """RESIN_M_MOE_ORDERED=1: run Humming's fast stream-K indexed GEMM tiles (use_batch_invariant=False) with
    slice-ordered epilogue reduction (sm90/k3_fp8_gemm.humming_ordered_include), so outputs are deterministic and
    bit-identical across runs and CUDA graph replays while keeping stream-K speed."""
    return os.environ.get("RESIN_M_MOE_ORDERED", "0") == "1"


TILE_ROWS_SETTING = "ARC_MOE_TILE_ROWS"
TILE_ROWS = ("padded", "routed")


def tile_rows() -> str:
    """What selects each call's Humming tuning entry (ARC_MOE_TILE_ROWS):

    padded (default, vLLM's rule): the rows the expert kernel receives, ceil(rows * top_k * local / experts). Under
        fixed-capacity expert parallelism (every decode, draft and verify graph) that is world_size x capacity rows,
        padding included, so the entry is chosen as if every rank's buffer were full.
    routed: this call's routes to local experts, counted on the GPU and read back (one device-to-host read per MoE
        call), in eager calls only. A captured graph keeps one kernel for every replay, so calls made while a graph
        is being captured keep the padded rule (VllmHummingExperts.padded_in_capture counts them).

    Only the tuning entry (kernel config and route block) changes; Humming's scatter layout for the activation still
    follows the padded route count, as in vLLM (that switch can change numerics and is not part of this setting)."""
    value = os.environ.get(TILE_ROWS_SETTING, "padded").strip() or "padded"
    if value not in TILE_ROWS:
        raise ValueError(f"{TILE_ROWS_SETTING}={value!r}: expected one of {', '.join(TILE_ROWS)}")
    return value


def humming_version() -> str:
    """The installed humming-kernels version (tuning tables are measured per version)."""
    from importlib.metadata import version

    return version("humming-kernels")


def importable() -> bool:
    """Whether Humming imports in this process. The runner agrees on selected(), importable() and deterministic()
    across ranks (cuda.rank_invariant_settings, its single agreement) before it prepares any expert weights."""
    try:
        import humming.forward  # noqa: F401
        import humming.transform  # noqa: F401
    except Exception:  # noqa: BLE001  (a missing package or a native component that does not load)
        return False
    return True


# ----------------------------------------------------------------------------------------------------------------
# Step 1. vllm/model_executor/layers/quantization/utils/fp8_utils.py: per_token_group_quant_fp8 with UE8M0 scales, which
# vLLM runs as torch.ops._C.per_token_group_fp8_quant. The arithmetic is vLLM's Triton form of that op
# (_per_token_group_quant_fp8), with one program per row instead of per group. One difference from the Triton form:
# compared against vLLM's CUDA op in vLLM's image, the CUDA op clamps the scale to >= 1e-10 before rounding it to a
# power of two (it matters only for groups with amax < 4.5e-8, e.g. all zeros); this kernel does the same.


@triton.jit
def _per_token_group_quant_fp8_ue8m0(y_ptr, y_q_ptr, y_s_ptr, y_row_stride, columns, eps,
                                     GROUP: tl.constexpr, GROUPS_PAD: tl.constexpr, FP8_MAX_: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    groups = tl.arange(0, GROUPS_PAD)
    offsets = groups[:, None] * GROUP + tl.arange(0, GROUP)[None, :]
    mask = offsets < columns
    y = tl.load(y_ptr + row * y_row_stride + offsets, mask=mask, other=0.0).to(tl.float32)
    # vLLM: multiply by the reciprocal instead of dividing, to match PyTorch's tensor/scalar division.
    absmax = tl.maximum(tl.max(tl.abs(y), 1), eps)
    scale = tl.math.exp2(tl.ceil(tl.log2(tl.maximum(absmax * (1.0 / FP8_MAX_), 1e-10))))
    y_q = tl.clamp(y / scale[:, None], -FP8_MAX_, FP8_MAX_).to(y_q_ptr.dtype.element_ty)
    tl.store(y_q_ptr + row * columns + offsets, y_q, mask=mask)
    tl.store(y_s_ptr + row * (columns // GROUP) + groups, scale, mask=groups < columns // GROUP)


def per_token_group_quant_fp8(x: torch.Tensor, eps: float = 1e-10):
    """x [rows, K] BF16 -> (FP8 e4m3 [rows, K], fp32 power-of-two scales [rows, K / 128], row-major), as vLLM's MoE
    prepare step calls it on Hopper (group 128, row-major scales, UE8M0)."""
    rows, columns = x.shape
    assert columns % GROUP_SIZE == 0 and x.stride(-1) == 1
    if eps == 1e-10:
        # M9 (RESIN_M_HC_QUANT128): the HC transition that produced x already wrote these exact bytes.
        from resin_models_cuda.deepseek_v41.lane_m import attached_group128, flag

        attached = attached_group128(x) if flag("hc_quant128") else None
        if attached is not None:
            x_q, x_s = attached
            if x_q.shape == x.shape and x_s.shape == (rows, columns // GROUP_SIZE):
                return x_q, x_s
    x_q = torch.empty(x.shape, device=x.device, dtype=torch.float8_e4m3fn)
    x_s = torch.empty(rows, columns // GROUP_SIZE, device=x.device, dtype=torch.float32)
    if rows:
        _per_token_group_quant_fp8_ue8m0[(rows,)](
            x, x_q, x_s, x.stride(0), columns, eps, GROUP=GROUP_SIZE,
            GROUPS_PAD=triton.next_power_of_2(columns // GROUP_SIZE), FP8_MAX_=FP8_MAX, num_warps=8)
    return x_q, x_s


# ----------------------------------------------------------------------------------------------------------------
# Step 2. The contract of vllm/model_executor/layers/fused_moe/moe_align_block_size.py: moe_align_block_size (a CUDA
# op in vLLM's _moe_C, which this engine does not build), re-implemented in Triton with device-side state only.
#   sorted_ids  [max_padded] int32: route indices (token * top_k + slot) grouped by local expert, each expert's segment
#               padded to a multiple of block_size; every other entry holds the sentinel topk_ids.numel().
#   expert_ids  [max_padded / block_size] int32: local expert of each block; -1 past the padded total (as vLLM's op
#               leaves them; Humming schedules only the blocks below the padded total).
#   num_padded  [1] int32: padded route count.
#   scatter_idx [numel, 1] int32 (optional): the route index for local routes, -1 otherwise.
# The route order inside an expert's segment follows atomic arrival, as in vLLM's kernel. Every output row depends only
# on its own route, so the order does not change results. Change from vLLM: only ids in [0, num_experts) are routes.
# Resin's EP transport fills unselected payload slots with the id num_experts (expert_parallel_kernels._routes), so
# the kernels must not read expert_map at that index.


@triton.jit
def _count_local_routes(topk_ids_ptr, expert_map_ptr, counts_ptr, route_key_ptr, scatter_idx_ptr, numel,
                        num_experts, num_local, HAS_SCATTER: tl.constexpr, DET: tl.constexpr, CHUNK: tl.constexpr):
    routes = tl.program_id(0) * CHUNK + tl.arange(0, CHUNK)
    in_range = routes < numel
    ids = tl.load(topk_ids_ptr + routes, mask=in_range, other=-1)
    local = tl.load(expert_map_ptr + ids, mask=in_range & (ids >= 0) & (ids < num_experts), other=-1)
    valid = local >= 0
    tl.atomic_add(counts_ptr + local, 1, mask=valid)
    if DET:
        key = tl.where(valid, (local << 20) | routes, (num_local << 20) | routes)
        tl.store(route_key_ptr + routes, key, mask=in_range)
    else:
        tl.store(route_key_ptr + routes, local, mask=in_range)
    if HAS_SCATTER:
        tl.store(scatter_idx_ptr + routes, tl.where(valid, routes, -1), mask=in_range)


@triton.jit
def _plan_expert_blocks(counts_ptr, cursor_ptr, expert_ids_ptr, num_padded_ptr,
                        NUM_LOCAL: tl.constexpr, LOCAL_PAD: tl.constexpr, BLOCK_SIZE: tl.constexpr,
                        DET: tl.constexpr):
    experts = tl.arange(0, LOCAL_PAD)
    owned = experts < NUM_LOCAL
    counts = tl.load(counts_ptr + experts, mask=owned, other=0)
    padded = (counts + BLOCK_SIZE - 1) // BLOCK_SIZE * BLOCK_SIZE
    starts = tl.cumsum(padded, 0) - padded
    if DET:
        excl = tl.cumsum(counts, 0) - counts
        tl.store(cursor_ptr + experts, starts - excl, mask=owned)
    else:
        tl.store(cursor_ptr + experts, starts, mask=owned)
    tl.store(num_padded_ptr, tl.sum(padded, 0))
    first_block = starts // BLOCK_SIZE
    blocks = padded // BLOCK_SIZE
    for j in range(0, tl.max(blocks, 0)):
        tl.store(expert_ids_ptr + first_block + j, experts, mask=owned & (j < blocks))


@triton.jit
def _scatter_local_routes(route_expert_ptr, cursor_ptr, sorted_ids_ptr, numel, CHUNK: tl.constexpr):
    routes = tl.program_id(0) * CHUNK + tl.arange(0, CHUNK)
    in_range = routes < numel
    local = tl.load(route_expert_ptr + routes, mask=in_range, other=-1)
    valid = local >= 0
    slot = tl.atomic_add(cursor_ptr + local, 1, mask=valid)
    tl.store(sorted_ids_ptr + slot, routes, mask=valid)


@triton.jit
def _scatter_sorted_routes(skeys_ptr, offset_ptr, sorted_ids_ptr, numel, num_local, CHUNK: tl.constexpr):
    pos = tl.program_id(0) * CHUNK + tl.arange(0, CHUNK)
    in_range = pos < numel
    key = tl.load(skeys_ptr + pos, mask=in_range, other=(num_local << 20))
    s_local = key >> 20
    s_route = key & 0xFFFFF
    valid = in_range & (s_local < num_local)
    base = tl.load(offset_ptr + s_local, mask=valid, other=0)
    tl.store(sorted_ids_ptr + base + pos, s_route, mask=valid)


@triton.jit
def _align_small(Ids, Map, Counts, Cursor, Sorted, Blocks, Total, Scatter, ValidRows, numel, num_experts, max_padded,
                 max_blocks, NUM_LOCAL: tl.constexpr, LOCAL_PAD: tl.constexpr, BLOCK_SIZE: tl.constexpr,
                 ROUTE_PAD: tl.constexpr, SORT_PAD: tl.constexpr, HAS_SCATTER: tl.constexpr,
                 TOP_K: tl.constexpr, HAS_VALID_ROWS: tl.constexpr):
    """RESIN_M_FUSED_ALIGN: the three kernels above and the buffer fills in one program whose threads meet at
    barriers. Deterministic: bitonic-sorts (local_expert, route_index) so routes inside each expert's segment appear in
    strictly ascending route order (zero atomic scatter jitter, required for ordered stream-K Humming CUDA graphs)."""
    expert = tl.arange(0, LOCAL_PAD)
    owned = expert < NUM_LOCAL
    tl.store(Counts + expert, tl.zeros((LOCAL_PAD,), tl.int32), mask=owned)
    tl.debug_barrier()
    routes = tl.arange(0, ROUTE_PAD)
    in_range = routes < numel
    if HAS_VALID_ROWS:
        vr = tl.load(ValidRows).to(tl.int32)
        active = in_range & ((routes // TOP_K) < vr)
    else:
        active = in_range
    ids = tl.load(Ids + routes, mask=active, other=-1)
    local = tl.load(Map + ids, mask=active & (ids >= 0) & (ids < num_experts), other=-1)
    valid = local >= 0
    tl.atomic_add(Counts + local, 1, mask=valid)
    if HAS_SCATTER:
        tl.store(Scatter + routes, tl.where(valid, routes, -1), mask=in_range)
    index = tl.arange(0, SORT_PAD)
    tl.store(Sorted + index, numel, mask=index < max_padded)
    tl.store(Blocks + index, -1, mask=index < max_blocks)
    tl.debug_barrier()
    counts = tl.load(Counts + expert, mask=owned, other=0)
    padded = (counts + BLOCK_SIZE - 1) // BLOCK_SIZE * BLOCK_SIZE
    starts = tl.cumsum(padded, 0) - padded
    excl = tl.cumsum(counts, 0) - counts
    tl.store(Cursor + expert, starts - excl, mask=owned)
    tl.store(Total, tl.sum(padded, 0))
    first, blocks = starts // BLOCK_SIZE, padded // BLOCK_SIZE
    for j in range(0, tl.max(blocks, 0)):
        tl.store(Blocks + first + j, expert, mask=owned & (j < blocks))
    tl.debug_barrier()
    keys = tl.where(valid, (local << 16) | routes, (NUM_LOCAL << 16) | routes)
    skeys = tl.sort(keys)
    s_local = skeys >> 16
    s_route = skeys & 0xFFFF
    s_valid = s_local < NUM_LOCAL
    base = tl.load(Cursor + s_local, mask=s_valid, other=0)
    tl.store(Sorted + base + routes, s_route, mask=s_valid)


FUSED_ALIGN_ROUTES = 2048  # RESIN_M_FUSED_ALIGN: the most routes the one-program alignment takes


def moe_align_block_size(topk_ids, block_size, num_experts, expert_map, num_local, *, return_scatter_idx=False,
                         fused=None, valid_rows=None):
    """vLLM's moe_align_block_size(topk_ids, block_size, num_experts, expert_map, ignore_invalid_experts=True,
    return_scatter_idx) with the same buffer sizes. topk_ids [rows, top_k] int32 global ids; expert_map [num_experts]
    int32 global -> local id, -1 for other ranks' experts. ``fused`` (default RESIN_M_FUSED_ALIGN) runs it as one
    program (_align_small) up to FUSED_ALIGN_ROUTES routes."""
    device = topk_ids.device
    numel = topk_ids.numel()
    max_padded = numel + num_experts * (block_size - 1)
    if numel < num_experts:
        max_padded = min(numel * block_size, max_padded)
    allow_fast_large = fused is not False
    if fused is None:
        from resin_models_cuda.deepseek_v41.lane_m import flag

        fused = flag("fused_align")
    if fused and 0 < numel <= FUSED_ALIGN_ROUTES:
        max_blocks = triton.cdiv(max_padded, block_size)
        small = torch.empty(max_padded + max_blocks + 1 + 2 * num_local, dtype=torch.int32, device=device)
        sorted_ids, expert_ids, num_padded, counts, cursor = small.split(
            (max_padded, max_blocks, 1, num_local, num_local))
        scatter_idx = torch.empty(numel, 1, dtype=torch.int32, device=device) if return_scatter_idx else None
        vr_tensor = (
            valid_rows
            if isinstance(valid_rows, torch.Tensor)
            else (torch.tensor(valid_rows, dtype=torch.int32, device=device) if valid_rows is not None else None)
        )
        _align_small[(1,)](topk_ids, expert_map, counts, cursor, sorted_ids, expert_ids, num_padded, scatter_idx,
                           vr_tensor, numel, num_experts, max_padded, max_blocks, NUM_LOCAL=num_local,
                           LOCAL_PAD=max(2, triton.next_power_of_2(num_local)), BLOCK_SIZE=block_size,
                           ROUTE_PAD=max(2, triton.next_power_of_2(numel)),
                           SORT_PAD=max(2, triton.next_power_of_2(max_padded)),
                           HAS_SCATTER=return_scatter_idx, TOP_K=int(topk_ids.shape[-1]),
                           HAS_VALID_ROWS=vr_tensor is not None, num_warps=8)
        if return_scatter_idx:
            return sorted_ids, expert_ids, num_padded, scatter_idx
        return sorted_ids, expert_ids, num_padded
    if allow_fast_large and numel > FUSED_ALIGN_ROUTES:
        from resin_models_cuda.deepseek_v41.lane_m import flag as _lm_flag
        from resin_models_cuda.deepseek_v41.sm90 import prefill_align_fast

        if num_local <= prefill_align_fast.MAX_LOCAL_EXPERTS and prefill_align_fast.is_enabled():
            return prefill_align_fast.align_large(
                topk_ids, block_size, num_experts, expert_map, num_local,
                return_scatter_idx=return_scatter_idx, valid_rows=valid_rows, pdl=_lm_flag("pdl"),
            )
    if valid_rows is not None and topk_ids.shape[0]:
        active = torch.arange(topk_ids.shape[0], device=device) < valid_rows
        topk_ids = torch.where(active[:, None], topk_ids, num_experts)
    sorted_ids = torch.full((max_padded,), numel, dtype=torch.int32, device=device)
    expert_ids = torch.full((triton.cdiv(max_padded, block_size),), -1, dtype=torch.int32, device=device)
    num_padded = torch.empty(1, dtype=torch.int32, device=device)
    scatter_idx = torch.empty(numel, 1, dtype=torch.int32, device=device) if return_scatter_idx else None
    counts = torch.zeros(num_local, dtype=torch.int32, device=device)
    cursor = torch.empty(num_local, dtype=torch.int32, device=device)
    route_key = torch.empty(numel, dtype=torch.int32, device=device)
    det_large = numel < (1 << 20) and num_local < 1024
    chunk = 1024
    grid = (triton.cdiv(numel, chunk),)
    _count_local_routes[grid](topk_ids, expert_map, counts, route_key, scatter_idx, numel, num_experts, num_local,
                              HAS_SCATTER=return_scatter_idx, DET=det_large, CHUNK=chunk, num_warps=4)
    _plan_expert_blocks[(1,)](counts, cursor, expert_ids, num_padded, NUM_LOCAL=num_local,
                              LOCAL_PAD=max(2, triton.next_power_of_2(num_local)), BLOCK_SIZE=block_size,
                              DET=det_large, num_warps=4)
    if det_large:
        skeys, _ = torch.sort(route_key)
        _scatter_sorted_routes[grid](skeys, cursor, sorted_ids, numel, num_local, CHUNK=chunk, num_warps=4)
    else:
        _scatter_local_routes[grid](route_key, cursor, sorted_ids, numel, CHUNK=chunk, num_warps=4)
    if return_scatter_idx:
        return sorted_ids, expert_ids, num_padded, scatter_idx
    return sorted_ids, expert_ids, num_padded


# ----------------------------------------------------------------------------------------------------------------
# Step 6. vllm/model_executor/layers/fused_moe/moe_fused_mul_sum.py: moe_fused_mul_sum_kernel, _heuristic_config.


@triton.jit
def _moe_fused_mul_sum_kernel(
    inputs_ptr,
    topk_weights_ptr,
    outputs_ptr,
    top_ids_ptr,
    expert_map_ptr,
    num_valid_tokens_ptr,
    residual_ptr,
    stride_m,
    num_experts,
    has_topk_ids: tl.constexpr,
    has_expert_map: tl.constexpr,
    has_num_valid: tl.constexpr,
    has_residual: tl.constexpr,
    top_k: tl.constexpr,
    hidden_size: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    # One CTA per token row. Slots whose expert is not local (expert map < 0) or invalid are skipped. Changes from
    # vLLM: an id is valid only in [0, num_experts) (vLLM: >= 0; Resin's EP transport pads with num_experts), and a row
    # without a valid id is written as zeros (vLLM returns early and leaves it untouched), so the output needs no
    # separate zero fill.
    pid_m = tl.program_id(0)
    row_valid = (pid_m < tl.load(num_valid_tokens_ptr).to(tl.int32)) if has_num_valid else True
    w_row = topk_weights_ptr + pid_m * top_k

    takes = ()
    weights = ()
    if has_topk_ids:
        for n in tl.static_range(top_k):
            id_val = tl.load(top_ids_ptr + pid_m * top_k + n)
            valid = row_valid & (id_val >= 0) & (id_val < num_experts)
            take = valid
            if has_expert_map:
                local_id = tl.load(expert_map_ptr + tl.where(valid, id_val, 0))
                take = valid & (local_id >= 0)
            takes += (take,)
            weights += (tl.load(w_row + n).to(tl.float32),)
    else:
        for n in tl.static_range(top_k):
            takes += (row_valid,)
            weights += (tl.load(w_row + n).to(tl.float32),)

    n_tiles: tl.constexpr = (hidden_size + BLOCK_K - 1) // BLOCK_K
    a_row = inputs_ptr + pid_m.to(tl.int64) * stride_m
    out_row = outputs_ptr + pid_m * hidden_size

    for t in tl.range(0, n_tiles):
        offs_k = t * BLOCK_K + tl.arange(0, BLOCK_K)
        kmask = offs_k < hidden_size
        acc = tl.zeros((BLOCK_K,), dtype=tl.float32)
        for n in tl.static_range(top_k):
            if takes[n]:
                a = tl.load(a_row + n * hidden_size + offs_k, mask=kmask, other=0.0)
                acc += a.to(tl.float32) * weights[n]
        out_val = acc.to(outputs_ptr.dtype.element_ty)
        if has_residual:
            res = tl.load(residual_ptr + pid_m * hidden_size + offs_k, mask=kmask, other=0.0).to(
                outputs_ptr.dtype.element_ty
            )
            out_val = (out_val.to(tl.float32) + res.to(tl.float32)).to(outputs_ptr.dtype.element_ty)
        tl.store(out_row + offs_k, out_val, mask=kmask)


def _mul_sum_launch_config(hidden_size, element_size, device_index):
    is_fp32 = element_size > 2
    max_block_k = 256 if is_fp32 else 512
    num_warps = 4 if is_fp32 else 2
    if not is_fp32 and hidden_size >= 1024:
        capability = torch.cuda.get_device_capability(device_index)
        if capability >= (7, 5):
            max_block_k = 4096
            num_warps = 8 if capability == (7, 5) else 16
    block_k = max(128, min(triton.next_power_of_2(hidden_size), max_block_k))
    return block_k, num_warps, 3


def moe_fused_mul_sum(inputs, topk_weights, outputs, topk_ids, expert_map, num_experts, *, valid_rows=None,
                      residual=None):
    """outputs[t] = sum over local slots n of topk_weights[t, n] * inputs[t, n] (fp32 accumulation), plus optional
    residual[t] (rounded in outputs.dtype to match partial + shared bit-for-bit).
    inputs [tokens, top_k, hidden]; expert_map None when every expert is local; ids outside [0, num_experts) or
    rows >= valid_rows are skipped (written as 0 + residual)."""
    tokens, top_k, hidden_size = inputs.shape
    block_k, num_warps, num_stages = _mul_sum_launch_config(hidden_size, inputs.element_size(),
                                                            inputs.device.index or 0)
    vr_tensor = (
        valid_rows
        if isinstance(valid_rows, torch.Tensor)
        else (torch.tensor(valid_rows, dtype=torch.int32, device=inputs.device) if valid_rows is not None else None)
    )
    res_tensor = residual.contiguous() if residual is not None else None
    _moe_fused_mul_sum_kernel[(tokens,)](
        inputs, topk_weights, outputs, topk_ids, expert_map, vr_tensor, res_tensor, top_k * hidden_size, num_experts,
        True, expert_map is not None, vr_tensor is not None, res_tensor is not None, top_k, hidden_size, block_k,
        num_warps=num_warps, num_stages=num_stages)
    return outputs


# ----------------------------------------------------------------------------------------------------------------
# Weight preparation and the forward pass.


def _input_schema():
    """vllm/model_executor/layers/quantization/utils/humming/schema.py: quant_key_to_input_schema(kFp8Dynamic128Sym),
    the schema vLLM's oracle (fused_moe/oracle/mxfp4.py: _humming_input_schema) uses on Hopper for MXFP8 checkpoints."""
    from humming import dtypes
    from humming.config import InputQuantizationMode
    from humming.schema import HummingInputSchema

    return HummingInputSchema(a_dtype=dtypes.float8e4m3, input_scale_group_size=GROUP_SIZE,
                              input_scale_dtype=dtypes.float32, input_quant_mode=InputQuantizationMode.DynamicGroup)


def _to_humming(weight, scale, shape_n_stacks, *, num_experts, input_schema):
    """vllm/model_executor/layers/quantization/utils/humming/moe.py: _process_single_sublayer for an MXFP4 sublayer
    (convert to Humming's schema, check the input schema without fallback, pad N to 256 and K to 128, transform).
    weight [E, N, K/2] uint8 (packed e2m1, low nibble first), scale [E, N, K/32] uint8 (UE8M0)."""
    from humming.schema import Mxfp4WeightSchema
    from humming.transform import prepare_and_transform_humming_tensors

    shape_n, shape_k = weight.shape[1], weight.shape[2] * 2
    weight_schema, tensors = Mxfp4WeightSchema().convert_humming(
        tensors={"weight": weight, "weight_scale": scale}, shape_n_stacks=shape_n_stacks, shape_k_stacks=[shape_k],
        param_dtype=torch.bfloat16, num_experts=num_experts)
    if not input_schema.is_compatible_with(weight_schema, torch.bfloat16):
        raise ValueError(f"Humming cannot run {input_schema} with {weight_schema} on this GPU")
    config, tensors = prepare_and_transform_humming_tensors(
        tensors=tensors, shape_n=shape_n, shape_k=shape_k, pad_n_to_multiple=256, pad_k_to_multiple=128,
        input_schema=input_schema, weight_schema=weight_schema, has_bias=False, num_experts=num_experts,
        torch_dtype=torch.bfloat16, device=weight.device)
    return config, tensors


def _reuse_storage(source: torch.Tensor, prepared: torch.Tensor) -> torch.Tensor:
    """Move a prepared tensor into the checkpoint buffer it replaces when the byte counts match (the EP layouts), so
    the model does not hold both copies. Padded layouts (an expert-TP slice that is not a multiple of 128) keep the
    new tensor."""
    if source.nbytes != prepared.nbytes or not source.is_contiguous():
        return prepared
    raw = source.view(torch.uint8).view(-1)
    raw.copy_(prepared.contiguous().view(torch.uint8).view(-1))
    return raw.view(prepared.dtype).view(prepared.shape)


@dataclass
class RoutePlan:
    """One call's routing, as HummingIndexedExperts.apply prepares it."""

    topk_ids: torch.Tensor  # [rows, top_k] int32, global expert ids
    valid_shape_m: int  # vLLM's estimate of local routes; selects tuning entries
    w13: tuple  # (sorted_ids, expert_ids, num_padded) for the w13 GEMM's block size
    w2: tuple  # the same for the w2 GEMM's block size
    scatter_idx: torch.Tensor | None  # Humming process_input's scatter layout under EP with many routes
    partial: bool  # this rank owns a subset of the experts (EP)


class VllmHummingExperts(nn.Module):
    """One MoE layer's local experts in Humming's layout, executed like vLLM's HummingIndexedExperts.

    Construction consumes checkpoint-layout experts (w13 rows [up | gate], packed e2m1 bytes, UE8M0 scale per 32 inputs)
    and overwrites their buffers with the prepared tensors when the sizes allow."""

    tile_rows = "padded"  # ARC_MOE_TILE_ROWS, read at construction (see tile_rows())
    padded_in_capture = 0  # routed-rule calls that kept the padded rule because a graph was being captured

    def __init__(self, w13, w13_scale, w2, w2_scale, *, start: int, num_experts: int, swiglu_limit: float,
                 deterministic: bool = False, local_ids=None):
        super().__init__()
        local, rows, _ = w13.shape
        inter = rows // 2
        self.start, self.num_experts, self.num_local = int(start), int(num_experts), int(local)
        # RESIN_M_MOE_PLACEMENT (expert_placement.py): the global id of each local expert slot when the rank's
        # experts are not [start, start + local); None is the contiguous shard.
        if local_ids is not None:
            local_ids = tuple(int(e) for e in local_ids)
            if len(local_ids) != local or len(set(local_ids)) != local or not all(
                0 <= e < self.num_experts for e in local_ids
            ):
                raise ValueError(f"local_ids must be {local} distinct expert ids below {self.num_experts}")
        self.local_ids = local_ids
        self.hidden = int(w2.shape[1])
        self.inter = inter
        u8 = torch.uint8
        with torch.no_grad():
            # vLLM's w13 is [w1 (gate) | w3 (up)]: its weight loader puts shard w1 first; the checkpoint buffer is
            # [up | gate].
            w13_vllm = torch.cat((w13.view(u8)[:, inter:], w13.view(u8)[:, :inter]), 1)
            s13_vllm = torch.cat((w13_scale.view(u8)[:, inter:], w13_scale.view(u8)[:, :inter]), 1)
            input_schema = _input_schema()
            self.w13_config, t13 = _to_humming(w13_vllm, s13_vllm, [inter, inter], num_experts=local,
                                               input_schema=input_schema)
            del w13_vllm, s13_vllm
            # Humming edits its input weight in place (process_fused_e8m0_scale) and the result is copied back over
            # the checkpoint buffer below, so it works on a copy.
            self.w2_config, t2 = _to_humming(w2.view(u8).clone(), w2_scale.view(u8).clone(), [self.hidden],
                                             num_experts=local, input_schema=input_schema)
            self.register_buffer("w13_weight", _reuse_storage(w13, t13["weight"]), persistent=False)
            self.register_buffer("w13_scale", _reuse_storage(w13_scale, t13["weight_scale"]), persistent=False)
            self.register_buffer("w13_scale_2", t13["weight_scale_2"], persistent=False)
            self.register_buffer("w2_weight", _reuse_storage(w2, t2["weight"]), persistent=False)
            self.register_buffer("w2_scale", _reuse_storage(w2_scale, t2["weight_scale"]), persistent=False)
            self.register_buffer("w2_scale_2", t2["weight_scale_2"], persistent=False)
        device = w13.device
        expert_map = torch.full((self.num_experts,), -1, dtype=torch.int32, device=device)
        if self.local_ids is None:
            expert_map[self.start:self.start + local] = torch.arange(local, dtype=torch.int32, device=device)
        else:
            ids = torch.tensor(self.local_ids, dtype=torch.long, device=device)
            expert_map[ids] = torch.arange(local, dtype=torch.int32, device=device)
        self.register_buffer("expert_map", expert_map, persistent=False)
        # vllm/utils/humming.py: create_humming_locks (stream-K reduction locks, 8 per SM).
        sms = torch.cuda.get_device_properties(device).multi_processor_count
        self.register_buffer("locks", torch.zeros(sms * 8, dtype=torch.int32, device=device), persistent=False)
        self.num_sms = sms
        # HummingExpertsBase.init_humming_moe with VLLM_HUMMING_USE_F16_ACCUM=0 and the indexed GEMM;
        # VLLM_BATCH_INVARIANT is `deterministic` (vLLM's default is off). RESIN_M_MOE_ORDERED=1 unlocks stream-K
        # tiles (use_batch_invariant=False) while keeping bit-exact determinism via ordered slice reduction.
        self.deterministic = bool(deterministic)
        self.ordered = ordered()
        self.use_batch_invariant = self.deterministic and not self.ordered
        self.include = None
        if self.ordered:
            from resin_models_cuda.deepseek_v41.sm90.k3_fp8_gemm import humming_ordered_include

            self.include = humming_ordered_include()
        self.compute_config = json.dumps({"use_batch_invariant": self.use_batch_invariant, "use_f16_accum": False,
                                          "gemm_type": "indexed"})
        self.w13_tuning, self.w2_tuning = self._tunings(torch.cuda.get_device_name(device))
        self.tile_rows = tile_rows()
        self.w13_tuning_json = json.dumps(self.w13_tuning)
        self.w2_tuning_json = json.dumps(self.w2_tuning)
        self._compile_gemms(device)
        self.activation = humming_activation(swiglu_limit)

    @contextmanager
    def _ordered_headers(self):
        if self.include is None:
            yield
            return
        from humming.jit.compiler import Compiler

        own = Compiler.__dict__["humming_include_dir"]
        Compiler.humming_include_dir = staticmethod(lambda: self.include)
        try:
            yield
        finally:
            Compiler.humming_include_dir = own

    def _tunings(self, device_name: str) -> tuple[list, list]:
        """The w13 and w2 tuning lists: Humming's heuristics as vLLM calls them, with the measured entries of the
        table ARC_MOE_TUNING_TABLE names spliced in (resin_models_cuda.moe_tuning; unset by default, and then the
        lists are Humming's own). self.tuning_applied records the table and every entry used."""
        from humming.tune import get_heuristics_config

        from resin_models_cuda import moe_tuning

        table = moe_tuning.table_from_setting()
        version = humming_version() if table is not None else ""
        self.tuning_applied = moe_tuning.Applied()
        tunings = []
        for gemm, config in (("w13", self.w13_config), ("w2", self.w2_config)):
            heuristic = get_heuristics_config(layer_config=config, use_f16_accum=False,
                                              use_batch_invariant=self.use_batch_invariant, gemm_type="indexed")
            tunings.append(moe_tuning.measured_tuning(
                heuristic, gemm=gemm, layer=config.to_str(), batch_invariant=self.use_batch_invariant,
                device=device_name, humming=version, table=table, applied=self.tuning_applied))
        moe_tuning.warn_if_unused(table, self.tuning_applied, device=device_name, humming=version)
        return tunings[0], tunings[1]

    def _compile_gemms(self, device):
        """Compile every GEMM kernel the w13 and w2 tuning lists can select, at load. Humming otherwise compiles a
        list's kernels together on its first use (the first prefill or graph capture); this is the same call with the
        same strings humming_forward passes, so later calls find them cached (HUMMING_CACHE_DIR keeps the cubins)."""
        from humming.kernel.humming import HummingKernel

        with self._ordered_headers():
            for config, tuning in ((self.w13_config, self.w13_tuning_json), (self.w2_config, self.w2_tuning_json)):
                HummingKernel.prepare_kernels(config.to_str(), self.compute_config, tuning, device)

    @staticmethod
    def _block_size(tuning, valid_shape_m):
        """HummingIndexedExperts.prepare_humming_moe_kwargs: the M block of the tuning entry covering valid_shape_m."""
        for lower, upper, config in tuning:
            if lower < valid_shape_m <= upper:
                return config["block_shape"][0]
        return 64

    def local_routes(self, indices: torch.Tensor) -> int:
        """This call's routes to this rank's experts (padding ids, num_experts, are not routes). Reads the count back
        to the host, so it synchronizes with the GPU."""
        ids = indices.to(torch.int32)
        if self.local_ids is None:
            return int(((ids >= self.start) & (ids < self.start + self.num_local)).sum().item())
        valid = (ids >= 0) & (ids < self.num_experts)
        local = self.expert_map[torch.where(valid, ids, 0).long()]
        return int((valid & (local >= 0)).sum().item())

    def plan(self, indices: torch.Tensor, *, valid_rows=None) -> RoutePlan:
        """HummingIndexedExperts.prepare_humming_moe_kwargs: tuning-entry block sizes and the per-expert route plans
        for both GEMMs (one plan when their block sizes agree)."""
        rows, top_k = indices.shape
        numel = rows * top_k
        # vLLM: estimate_local_valid_shape_m, used only to pick tuning entries.
        valid_shape_m = math.ceil(numel * self.num_local / self.num_experts)
        topk_ids = indices.to(torch.int32).contiguous()
        if self.tile_rows == "routed":
            if torch.cuda.is_current_stream_capturing():
                self.padded_in_capture += 1
            else:
                if valid_rows is not None and rows:
                    active = torch.arange(rows, device=topk_ids.device) < valid_rows
                    topk_ids = torch.where(active[:, None], topk_ids, self.num_experts)
                    valid_rows = None
                valid_shape_m = max(1, self.local_routes(topk_ids))
        block_13 = self._block_size(self.w13_tuning, valid_shape_m)
        block_2 = self._block_size(self.w2_tuning, valid_shape_m)
        # vLLM passes an expert map only under EP; a rank that owns every expert (TP) passes none.
        partial = self.num_local != self.num_experts
        use_scatter = partial and numel > 2 * self.num_sms
        align = moe_align_block_size(topk_ids, block_13, self.num_experts, self.expert_map, self.num_local,
                                     return_scatter_idx=use_scatter, valid_rows=valid_rows)
        plan_2 = align[:3] if block_2 == block_13 else moe_align_block_size(
            topk_ids, block_2, self.num_experts, self.expert_map, self.num_local, valid_rows=valid_rows)
        return RoutePlan(topk_ids=topk_ids, valid_shape_m=valid_shape_m, w13=align[:3], w2=plan_2,
                         scatter_idx=align[3] if use_scatter else None, partial=partial)

    def gate_up(self, hidden: torch.Tensor, plan: RoutePlan):
        """Steps 1 and 3: FP8 input per 128 columns (power-of-two scales), then the w13 GEMM.
        Returns (x_q, x_scale, gate_up [rows * top_k, 2 * inter] BF16, vLLM order [gate | up])."""
        from humming.forward import humming_forward

        x_q, x_scale = per_token_group_quant_fp8(hidden.to(torch.bfloat16).contiguous())
        rows, top_k = plan.topk_ids.shape
        gate_up = torch.empty(rows * top_k, 2 * self.inter, dtype=torch.bfloat16, device=hidden.device)
        sorted_ids, expert_ids, num_padded = plan.w13
        with self._ordered_headers():
            humming_forward(self.w13_config, inputs=x_q, weight=self.w13_weight, weight_scale=self.w13_scale,
                            weight_scale_2=self.w13_scale_2, input_scale=x_scale, outputs=gate_up, locks=self.locks,
                            sorted_ids=sorted_ids, expert_ids=expert_ids, num_tokens_padded=num_padded, top_k=top_k,
                            valid_shape_m=plan.valid_shape_m, compute_config=self.compute_config,
                            tuning_config=self.w13_tuning_json)
        return x_q, x_scale, gate_up

    def activate(self, gate_up: torch.Tensor, plan: RoutePlan):
        """Step 4: clamped SwiGLU and FP8 per 128 columns in Humming's process_input.
        Returns (act [rows * top_k, inter] FP8 e4m3, act_scale fp32)."""
        from humming.forward import may_process_input

        act = torch.empty(gate_up.shape[0], self.inter, dtype=torch.float8_e4m3fn, device=gate_up.device)
        act, act_scale, _ = may_process_input(self.w2_config, inputs=gate_up, outputs=act, token_scales=None,
                                              hadamard_block_size=0,
                                              layout="scatter" if plan.scatter_idx is not None else "normal",
                                              scatter_idx=plan.scatter_idx, **self.activation)
        return act, act_scale

    def down(self, act: torch.Tensor, act_scale: torch.Tensor, plan: RoutePlan) -> torch.Tensor:
        """Step 5: the w2 GEMM. Returns [rows * top_k, dim] BF16, one row per (token, routed expert)."""
        from humming.forward import humming_forward

        down = torch.empty(act.shape[0], self.hidden, dtype=torch.bfloat16, device=act.device)
        sorted_ids, expert_ids, num_padded = plan.w2
        with self._ordered_headers():
            humming_forward(self.w2_config, inputs=act, weight=self.w2_weight, weight_scale=self.w2_scale,
                            weight_scale_2=self.w2_scale_2, input_scale=act_scale, outputs=down, locks=self.locks,
                            sorted_ids=sorted_ids, expert_ids=expert_ids, num_tokens_padded=num_padded, top_k=1,
                            valid_shape_m=plan.valid_shape_m, compute_config=self.compute_config,
                            tuning_config=self.w2_tuning_json)
        return down

    def combine(self, down: torch.Tensor, weights: torch.Tensor, plan: RoutePlan, out_dtype, *,
                valid_rows=None, residual: torch.Tensor | None = None) -> torch.Tensor:
        """Step 6: fp32 sum of routing weight x expert output over each token's local experts (rows without one are
        written as 0), optionally fusing residual (shared expert) addition in the same kernel."""
        rows, top_k = plan.topk_ids.shape
        output = torch.empty(rows, self.hidden, dtype=out_dtype, device=down.device)
        return moe_fused_mul_sum(down.view(rows, top_k, self.hidden), weights.contiguous(), output, plan.topk_ids,
                                 self.expert_map if plan.partial else None, self.num_experts, valid_rows=valid_rows,
                                 residual=residual)

    def forward(self, hidden, indices, weights, *, out_dtype=torch.float32, valid_rows=None,
                residual: torch.Tensor | None = None, residual_stream: torch.cuda.Stream | None = None):
        """hidden [rows, dim] BF16, indices [rows, top_k] global expert ids, weights [rows, top_k] ->
        [rows, dim] out_dtype: the sum over this rank's experts (rows with no local expert are 0), plus optional
        residual synced from residual_stream right before the combine epilogue."""
        if not indices.shape[0]:
            return torch.zeros(0, self.hidden, dtype=out_dtype, device=hidden.device)
        plan = self.plan(indices, valid_rows=valid_rows)
        _, _, gate_up = self.gate_up(hidden, plan)
        act, act_scale = self.activate(gate_up, plan)
        down = self.down(act, act_scale, plan)
        if residual_stream is not None:
            torch.cuda.current_stream(hidden.device).wait_stream(residual_stream)
        return self.combine(down, weights, plan, out_dtype, valid_rows=valid_rows, residual=residual)
