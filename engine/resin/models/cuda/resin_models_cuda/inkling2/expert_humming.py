"""Inkling 2 routed experts on Hopper through vLLM's Humming GEMMs (W4A16, W8A16).

This follows vLLM's Hopper path for Inkling 2 (vllm/models/inkling2/nvidia/moe.py
and ops/moe_sm90.py, nightly 0.35.0rc1.dev16+g1b7ddf0ef):

1. `moe_align_block_size` groups each local route (token * top_k + slot) by
   expert, padded to the GEMM's row block.
2. The w13 Humming GEMM reads each route's BF16 token row and writes BF16
   [routes, 2 * intermediate] in the checkpoint's interleaved (gate, up) order.
3. Capped SwiGLU times the route weight, rounded to BF16 (Inkling's
   `_capped_swiglu`, the arithmetic of vLLM's `_situ`).
4. The w2 Humming GEMM writes one BF16 row per route.
5. Each token's local routes are summed in FP32.

Activations are never quantized. NVFP4 weights keep their e4m3 block scales,
and each expert's FP32 global scale is `weight_amax / outer_scale_denominator`,
as vLLM computes it. MXFP8 weights keep their UE8M0 block scales. Routes are
computed independently, so the order inside an expert's segment does not change
any result. Batch-invariant tiles make each output one FP32
accumulation in a fixed order; otherwise vLLM's default tiles run without
stream-K, as vLLM's Inkling 2 path runs them.
"""

from __future__ import annotations

import os
from typing import Any

import torch
import triton
import triton.language as tl

from resin_models_cuda.humming_moe import (
    HummingExpertGemm,
    local_expert_map,
    moe_align_block_size,
    valid_shape_m,
)
from resin_models_cuda.inkling2.expert_quantization import _capped_swiglu

# GPU-only Triton is absent from the development type-checking environment.
jit: Any = triton.jit
FORMATS = ("nvfp4", "mxfp8")
# The route activation reads each route's (gate, up) BF16 pairs as one 32-bit word, several routes per program
# (`_activate_route_pairs`), instead of one route's 256 columns per program in two strided loads. Same arithmetic in
# the same order on the same BF16 inputs, so the same bits; "1" turns it on, anything else keeps `_activate_routes`.
PAIRED_ACTIVATE = "RESIN_KF_INKLING_ACTIVATE"
PAIR_ROUTES = 8  # routes per program
PAIR_COLUMNS = 128  # (gate, up) pairs per inner block; Inkling's 1,152 is nine of them


def paired_activate() -> bool:
    return os.environ.get(PAIRED_ACTIVATE) == "1"


def unsupported_reason(module) -> str | None:
    """Why this backend cannot run a module's experts, or None."""
    if any(precision not in FORMATS for precision in module.precision.values()):
        return f"Humming experts need NVFP4 or MXFP8 weights, got {module.precision}"
    if module.expert_tp_size > 1:
        return "Humming writes BF16 W2 partials; expert TP needs FP32 partials"
    return None


def prepare_backend(module, *, batch_invariant: bool = True):
    """Convert the checkpoint experts to Humming's layout once.

    The prepared tensors take over the checkpoint buffers where sizes allow.
    The module's own weight parameters are then emptied, so no caller can read
    the rewritten buffers as checkpoint data.
    """
    if getattr(module, "humming", None) is not None:
        return
    if reason := unsupported_reason(module):
        raise ValueError(reason)
    device = module.w13_weight.device
    gemms = {}
    for name in ("w13", "w2"):
        precision = module.precision[name]
        global_scale = None
        if precision == "nvfp4":
            amax = getattr(module, name + "_weight_amax")
            denominator = getattr(module, name + "_weight_outer_scale_denominator")
            global_scale = amax / denominator
        weight = getattr(module, name + "_weight")
        scale = getattr(module, name + "_weight_scale")
        gemms[name] = HummingExpertGemm(
            weight,
            scale,
            weight_format=precision,
            global_scale=global_scale,
            batch_invariant=batch_invariant,
            stream_k=False,
            storage=(weight, scale),
            locks=gemms["w13"].locks if gemms else None,
            gemm=name,
        )
    for name in ("w13", "w2"):
        for suffix in ("_weight", "_weight_scale"):
            getattr(module, name + suffix).data = torch.empty(
                0, dtype=getattr(module, name + suffix).dtype, device=device
            )
    module.humming = gemms
    module.humming_expert_map = local_expert_map(
        module.num_experts, module.expert_start, module.expert_count, device
    )


@jit
def _activate_routes(
    GateUp,
    Ids,
    Weights,
    Out,
    start,
    count,
    INTERMEDIATE: tl.constexpr,
    GATE_CAP: tl.constexpr,
    UP_CAP: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # Rows of other ranks' experts were never written by the w13 GEMM.
    route = tl.program_id(0).to(tl.int64)
    expert = tl.load(Ids + route)
    if (expert < start) | (expert >= start + count):
        return
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    inside = col < INTERMEDIATE
    gate = tl.load(GateUp + route * (2 * INTERMEDIATE) + 2 * col, inside, 0)
    up = tl.load(GateUp + route * (2 * INTERMEDIATE) + 2 * col + 1, inside, 0)
    value = _capped_swiglu(
        gate.to(tl.float32),
        up.to(tl.float32),
        tl.load(Weights + route),
        GATE_CAP,
        UP_CAP,
    )
    tl.store(Out + route * INTERMEDIATE + col, value, inside)


@jit
def _activate_route_pairs(
    Pairs,
    Ids,
    Weights,
    Out,
    routes,
    start,
    count,
    INTERMEDIATE: tl.constexpr,
    GATE_CAP: tl.constexpr,
    UP_CAP: tl.constexpr,
    ROUTES: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # Pairs is the w13 output read as int32: word c of a route holds gate (low half, element 2c) and up (high half,
    # element 2c + 1). A BF16 value is the top half of the FP32 with the same bits, so the shifts below are exact.
    route = tl.program_id(0).to(tl.int64) * ROUTES + tl.arange(0, ROUTES).to(tl.int64)
    present = route < routes
    expert = tl.load(Ids + route, present, -1)
    local = present & (expert >= start) & (expert < start + count)
    gamma = tl.load(Weights + route, local, 0)
    for first in tl.range(0, INTERMEDIATE, BLOCK):
        col = first + tl.arange(0, BLOCK)
        mask = local[:, None] & (col < INTERMEDIATE)[None, :]
        word = tl.load(Pairs + route[:, None] * INTERMEDIATE + col[None, :], mask, 0)
        gate = (word << 16).to(tl.float32, bitcast=True)
        up = (word & -65536).to(tl.float32, bitcast=True)
        value = _capped_swiglu(gate, up, gamma[:, None], GATE_CAP, UP_CAP)
        tl.store(Out + route[:, None] * INTERMEDIATE + col[None, :], value, mask)


def activate_routes(gate_up, ids, weights, out, start, count, gate_cap, up_cap):
    """out[route] = capped SwiGLU of gate_up[route]'s interleaved (gate, up) pairs times weights[route], BF16, for the
    routes whose expert is local; other rows are left unset. The kernel is `_activate_routes` unless
    RESIN_KF_INKLING_ACTIVATE=1 picks `_activate_route_pairs` (the same bits)."""
    routes, intermediate = out.shape
    if paired_activate():
        _activate_route_pairs[(triton.cdiv(routes, PAIR_ROUTES),)](
            gate_up.view(torch.int32),
            ids,
            weights,
            out,
            routes,
            start,
            count,
            intermediate,
            gate_cap,
            up_cap,
            PAIR_ROUTES,
            PAIR_COLUMNS,
            enable_fp_fusion=False,
        )
        return
    _activate_routes[(routes, triton.cdiv(intermediate, 256))](
        gate_up,
        ids,
        weights,
        out,
        start,
        count,
        intermediate,
        gate_cap,
        up_cap,
        256,
        enable_fp_fusion=False,
    )


@jit
def _combine_routes(
    Down,
    Ids,
    Out,
    start,
    count,
    H: tl.constexpr,
    TOP_K: tl.constexpr,
    BLOCK: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    total = tl.full((BLOCK,), 0, tl.float32)
    for k in tl.static_range(TOP_K):
        route = token * TOP_K + k
        expert = tl.load(Ids + route)
        local = (expert >= start) & (expert < start + count)
        value = tl.load(Down + route * H + cols, local & (cols < H), 0)
        total += value.to(tl.float32)
    tl.store(Out + token * H + cols, total, cols < H)


def local_experts(module, hidden, ids, weights):
    """A rank's FP32 sum over its local routes; each route is rounded to BF16."""
    rows, top_k = ids.shape
    routes = rows * top_k
    if not rows:
        return hidden.new_empty(hidden.shape, dtype=torch.float32)
    if hidden.dtype != torch.bfloat16:
        raise ValueError("Humming experts take BF16 activations")
    w13, w2 = module.humming["w13"], module.humming["w2"]
    valid_rows = valid_shape_m(routes, module.expert_count, module.num_experts)
    topk_ids = ids.to(torch.int32).contiguous()
    alignments = {}

    def alignment(gemm):
        block = gemm.block_size(valid_rows)
        if block not in alignments:
            alignments[block] = moe_align_block_size(
                topk_ids,
                block,
                module.num_experts,
                module.humming_expert_map,
                module.expert_count,
            )
        return alignments[block]

    gate_up = hidden.new_empty((routes, 2 * module.intermediate))
    w13(
        hidden.contiguous(), gate_up, alignment(w13), top_k=top_k, valid_rows=valid_rows
    )
    activated = hidden.new_empty((routes, module.intermediate))
    activate_routes(
        gate_up,
        topk_ids,
        weights.float().contiguous(),
        activated,
        module.expert_start,
        module.expert_count,
        module.gate_cap,
        module.up_cap,
    )
    down = hidden.new_empty((routes, module.hidden))
    w2(activated, down, alignment(w2), top_k=1, valid_rows=valid_rows)
    out = hidden.new_empty(hidden.shape, dtype=torch.float32)
    _combine_routes[(rows, triton.cdiv(module.hidden, 512))](
        down,
        topk_ids,
        out,
        module.expert_start,
        module.expert_count,
        module.hidden,
        top_k,
        512,
    )
    return out


__all__ = [
    "FORMATS",
    "PAIRED_ACTIVATE",
    "activate_routes",
    "local_experts",
    "paired_activate",
    "prepare_backend",
    "unsupported_reason",
]
