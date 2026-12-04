# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#
# Adapted from vLLM: the moe_align_block_size contract (vllm/model_executor/layers/fused_moe/moe_align_block_size.py,
# v0.33.0 revision 4ba787ec9959e566d3b587a796dff07673324da5) and the Humming indexed-expert flow of
# vllm/model_executor/layers/fused_moe/humming (v0.33.0) and vllm/models/inkling2/nvidia/ops/moe_sm90.py (nightly
# 0.35.0rc1.dev16+g1b7ddf0ef). Humming (humming-kernels, Apache-2.0, https://github.com/vllm-project/humming) is
# called as a library, unmodified.
"""vLLM's Hopper routed-expert GEMMs (Humming indexed GEMMs), shared by model families.

vLLM runs block-quantized experts on Hopper through Humming: a JIT GEMM library whose indexed form multiplies the
expert-sorted rows of each local expert by that expert's packed weights, widening the weights in registers. This
module holds the parts that do not depend on the model:

- `HummingExpertGemm`: one projection's experts converted to Humming's layout once, with the kernel tuning vLLM
  selects, compiled at construction. Weight formats:
    "mxfp4"  packed e2m1 with UE8M0 scales per 32 inputs (DeepSeek-V4.1; vLLM's Mxfp4WeightSchema);
    "nvfp4"  packed e2m1 with e4m3 scales per 16 inputs and an FP32 global scale per expert
             (vLLM's ModeloptNvfp4WeightSchema);
    "mxfp8"  e4m3 with UE8M0 scales per 32 inputs (vLLM's ModeloptMxfp8WeightSchema).
  Activations are BF16 (Humming's default input schema; W4A16/W8A16) or FP8 e4m3 with an FP32 scale per 128 columns
  ("fp8_group128", vLLM's kFp8Dynamic128Sym).
- `moe_align_block_size`: vLLM's route layout for the indexed GEMMs, in Triton with device-side state only.

Determinism. `batch_invariant=True` is vLLM's VLLM_BATCH_INVARIANT=1: Humming's batch-invariant tiles have no
stream-K and one warp per K slice of a tile, so each output is a single FP32 accumulation in a fixed order that does
not depend on the batch. `stream_k=False` keeps vLLM's default tiles but removes their stream-K splits, as vLLM's
Inkling 2 Hopper path always does; without it, split K ranges are added with BF16 atomics whose order varies between
runs.
"""

from __future__ import annotations

import json
from typing import Literal

import torch
import triton
import triton.language as tl

WeightFormat = Literal["mxfp4", "nvfp4", "mxfp8"]
InputFormat = Literal["bf16", "fp8_group128"]
WEIGHT_FORMATS: tuple[WeightFormat, ...] = ("mxfp4", "nvfp4", "mxfp8")
FP8_GROUP_SIZE = 128  # kFp8Dynamic128Sym: vLLM's Hopper activation group for FP8 inputs
# HummingIndexedExperts.prepare_humming_moe_kwargs: the row block when no tuning entry covers the row count.
DEFAULT_BLOCK_M = 64


def importable() -> bool:
    """Whether Humming imports in this process (a missing package or native component reads as False)."""
    try:
        import humming.forward  # noqa: F401
        import humming.transform  # noqa: F401
        import humming.tune  # noqa: F401
    except Exception:  # noqa: BLE001
        return False
    return True


# ----------------------------------------------------------------------------------------------------------------
# The contract of vllm/model_executor/layers/fused_moe/moe_align_block_size.py: moe_align_block_size (a CUDA op in
# vLLM's _moe_C, which this engine does not build), re-implemented in Triton with device-side state only.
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
def _count_local_routes(
    topk_ids_ptr,
    expert_map_ptr,
    counts_ptr,
    route_expert_ptr,
    scatter_idx_ptr,
    numel,
    num_experts,
    HAS_SCATTER: tl.constexpr,
    CHUNK: tl.constexpr,
):
    routes = tl.program_id(0) * CHUNK + tl.arange(0, CHUNK)
    in_range = routes < numel
    ids = tl.load(topk_ids_ptr + routes, mask=in_range, other=-1)
    local = tl.load(
        expert_map_ptr + ids, mask=in_range & (ids >= 0) & (ids < num_experts), other=-1
    )
    valid = local >= 0
    tl.atomic_add(counts_ptr + local, 1, mask=valid)
    tl.store(route_expert_ptr + routes, local, mask=in_range)
    if HAS_SCATTER:
        tl.store(scatter_idx_ptr + routes, tl.where(valid, routes, -1), mask=in_range)


@triton.jit
def _plan_expert_blocks(
    counts_ptr,
    cursor_ptr,
    expert_ids_ptr,
    num_padded_ptr,
    NUM_LOCAL: tl.constexpr,
    LOCAL_PAD: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    experts = tl.arange(0, LOCAL_PAD)
    owned = experts < NUM_LOCAL
    counts = tl.load(counts_ptr + experts, mask=owned, other=0)
    padded = (counts + BLOCK_SIZE - 1) // BLOCK_SIZE * BLOCK_SIZE
    starts = tl.cumsum(padded, 0) - padded
    tl.store(cursor_ptr + experts, starts, mask=owned)
    tl.store(num_padded_ptr, tl.sum(padded, 0))
    first_block = starts // BLOCK_SIZE
    blocks = padded // BLOCK_SIZE
    for j in range(0, tl.max(blocks, 0)):
        tl.store(expert_ids_ptr + first_block + j, experts, mask=owned & (j < blocks))


@triton.jit
def _scatter_local_routes(
    route_expert_ptr, cursor_ptr, sorted_ids_ptr, numel, CHUNK: tl.constexpr
):
    routes = tl.program_id(0) * CHUNK + tl.arange(0, CHUNK)
    in_range = routes < numel
    local = tl.load(route_expert_ptr + routes, mask=in_range, other=-1)
    valid = local >= 0
    slot = tl.atomic_add(cursor_ptr + local, 1, mask=valid)
    tl.store(sorted_ids_ptr + slot, routes, mask=valid)


@triton.jit
def _align_small(
    Ids,
    Map,
    Counts,
    Cursor,
    Sorted,
    Blocks,
    Total,
    numel,
    num_experts,
    max_padded,
    max_blocks,
    NUM_LOCAL: tl.constexpr,
    LOCAL_PAD: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    ROUTE_PAD: tl.constexpr,
    SORT_PAD: tl.constexpr,
):
    # The three steps below plus the buffer fills, in one program whose threads
    # meet at barriers: one launch instead of six.
    expert = tl.arange(0, LOCAL_PAD)
    owned = expert < NUM_LOCAL
    tl.store(Counts + expert, tl.zeros((LOCAL_PAD,), tl.int32), mask=owned)
    tl.debug_barrier()
    routes = tl.arange(0, ROUTE_PAD)
    in_range = routes < numel
    ids = tl.load(Ids + routes, mask=in_range, other=-1)
    local = tl.load(
        Map + ids, mask=in_range & (ids >= 0) & (ids < num_experts), other=-1
    )
    valid = local >= 0
    tl.atomic_add(Counts + local, 1, mask=valid)
    index = tl.arange(0, SORT_PAD)
    tl.store(Sorted + index, numel, mask=index < max_padded)
    tl.store(Blocks + index, -1, mask=index < max_blocks)
    tl.debug_barrier()
    counts = tl.load(Counts + expert, mask=owned, other=0)
    padded = (counts + BLOCK_SIZE - 1) // BLOCK_SIZE * BLOCK_SIZE
    starts = tl.cumsum(padded, 0) - padded
    tl.store(Cursor + expert, starts, mask=owned)
    tl.store(Total, tl.sum(padded, 0))
    first, blocks = starts // BLOCK_SIZE, padded // BLOCK_SIZE
    for j in range(0, tl.max(blocks, 0)):
        tl.store(Blocks + first + j, expert, mask=owned & (j < blocks))
    tl.debug_barrier()
    slot = tl.atomic_add(Cursor + local, 1, mask=valid)
    tl.store(Sorted + slot, routes, mask=valid)


SMALL_ALIGNMENT_ROUTES = 1024


def moe_align_block_size(
    topk_ids,
    block_size,
    num_experts,
    expert_map,
    num_local,
    *,
    return_scatter_idx=False,
):
    """vLLM's moe_align_block_size(topk_ids, block_size, num_experts, expert_map, ignore_invalid_experts=True,
    return_scatter_idx) with the same buffer sizes. topk_ids [rows, top_k] int32 global ids; expert_map [num_experts]
    int32 global -> local id, -1 for other ranks' experts."""
    device = topk_ids.device
    numel = topk_ids.numel()
    max_padded = numel + num_experts * (block_size - 1)
    if numel < num_experts:
        max_padded = min(numel * block_size, max_padded)
    if numel <= SMALL_ALIGNMENT_ROUTES and not return_scatter_idx:
        max_blocks = triton.cdiv(max_padded, block_size)
        small = torch.empty(
            max_padded + max_blocks + 1 + 2 * num_local,
            dtype=torch.int32,
            device=device,
        )
        sorted_ids, expert_ids, num_padded, counts, cursor = small.split(
            (max_padded, max_blocks, 1, num_local, num_local)
        )
        _align_small[(1,)](
            topk_ids,
            expert_map,
            counts,
            cursor,
            sorted_ids,
            expert_ids,
            num_padded,
            numel,
            num_experts,
            max_padded,
            max_blocks,
            NUM_LOCAL=num_local,
            LOCAL_PAD=triton.next_power_of_2(num_local),
            BLOCK_SIZE=block_size,
            ROUTE_PAD=triton.next_power_of_2(numel),
            SORT_PAD=triton.next_power_of_2(max_padded),
            num_warps=8,
        )
        return sorted_ids, expert_ids, num_padded
    sorted_ids = torch.full((max_padded,), numel, dtype=torch.int32, device=device)
    expert_ids = torch.full(
        (triton.cdiv(max_padded, block_size),), -1, dtype=torch.int32, device=device
    )
    num_padded = torch.empty(1, dtype=torch.int32, device=device)
    scatter_idx = (
        torch.empty(numel, 1, dtype=torch.int32, device=device)
        if return_scatter_idx
        else None
    )
    counts = torch.zeros(num_local, dtype=torch.int32, device=device)
    cursor = torch.empty(num_local, dtype=torch.int32, device=device)
    route_expert = torch.empty(numel, dtype=torch.int32, device=device)
    chunk = 1024
    grid = (triton.cdiv(numel, chunk),)
    _count_local_routes[grid](
        topk_ids,
        expert_map,
        counts,
        route_expert,
        scatter_idx,
        numel,
        num_experts,
        HAS_SCATTER=return_scatter_idx,
        CHUNK=chunk,
        num_warps=4,
    )
    _plan_expert_blocks[(1,)](
        counts,
        cursor,
        expert_ids,
        num_padded,
        NUM_LOCAL=num_local,
        LOCAL_PAD=triton.next_power_of_2(num_local),
        BLOCK_SIZE=block_size,
        num_warps=4,
    )
    _scatter_local_routes[grid](
        route_expert, cursor, sorted_ids, numel, CHUNK=chunk, num_warps=4
    )
    if return_scatter_idx:
        return sorted_ids, expert_ids, num_padded, scatter_idx
    return sorted_ids, expert_ids, num_padded


def local_expert_map(
    num_experts: int, start: int, num_local: int, device
) -> torch.Tensor:
    """[num_experts] int32: global expert id -> local id, -1 for other ranks' experts."""
    expert_map = torch.full((num_experts,), -1, dtype=torch.int32, device=device)
    expert_map[start : start + num_local] = torch.arange(
        num_local, dtype=torch.int32, device=device
    )
    return expert_map


def valid_shape_m(routes: int, num_local: int, num_experts: int) -> int:
    """vLLM's estimate_local_valid_shape_m: the expected local routes, which select tuning entries."""
    return -(-routes * num_local // num_experts)


# ----------------------------------------------------------------------------------------------------------------
# Weight preparation and the GEMM.


def _input_schema(input_format: InputFormat):
    """vllm/model_executor/layers/quantization/utils/humming/schema.py: quant_key_to_input_schema, for BF16 inputs
    (Humming's default schema) or kFp8Dynamic128Sym."""
    from humming.schema import HummingInputSchema

    if input_format == "bf16":
        return HummingInputSchema()
    if input_format != "fp8_group128":
        raise ValueError(f"unsupported Humming input format: {input_format}")
    from humming import dtypes
    from humming.config import InputQuantizationMode

    return HummingInputSchema(
        a_dtype=dtypes.float8e4m3,
        input_scale_group_size=FP8_GROUP_SIZE,
        input_scale_dtype=dtypes.float32,
        input_quant_mode=InputQuantizationMode.DynamicGroup,
    )


def _weight_schema(weight_format: WeightFormat):
    if weight_format == "mxfp4":
        from humming.schema import Mxfp4WeightSchema

        return Mxfp4WeightSchema()
    if weight_format == "nvfp4":
        from humming.schema.modelopt import ModeloptNvfp4WeightSchema

        return ModeloptNvfp4WeightSchema()
    if weight_format == "mxfp8":
        from humming.schema.modelopt import ModeloptMxfp8WeightSchema

        return ModeloptMxfp8WeightSchema()
    raise ValueError(f"unsupported Humming weight format: {weight_format}")


def _checkpoint_tensors(weight_format: WeightFormat, weight, scale, global_scale):
    """The tensors a weight schema converts, in vLLM's dtypes: e2m1 bytes, e4m3 values or UE8M0 bytes, as stored."""
    u8 = torch.uint8
    if weight_format == "mxfp4":
        return {"weight": weight.view(u8), "weight_scale": scale.view(u8)}
    if weight_format == "nvfp4":
        if global_scale is None:
            raise ValueError("NVFP4 Humming weights need a global scale per expert")
        return {
            "weight": weight.view(u8),
            "weight_scale": scale.view(torch.float8_e4m3fn),
            "weight_scale_2": global_scale.float().contiguous(),
        }
    return {"weight": weight.view(torch.float8_e4m3fn), "weight_scale": scale.view(u8)}


def reuse_storage(source: torch.Tensor, prepared: torch.Tensor) -> torch.Tensor:
    """Move a prepared tensor into the checkpoint buffer it replaces when the byte counts match, so the model does not
    hold both copies. Padded layouts keep the new tensor. The source buffer no longer holds checkpoint data after."""
    if source.nbytes != prepared.nbytes or not source.is_contiguous():
        return prepared
    raw = source.view(torch.uint8).view(-1)
    raw.copy_(prepared.contiguous().view(torch.uint8).view(-1))
    return raw.view(prepared.dtype).view(prepared.shape)


def create_locks(device) -> torch.Tensor:
    """vllm/utils/humming.py: create_humming_locks (stream-K reduction locks, 8 per SM)."""
    sms = torch.cuda.get_device_properties(device).multi_processor_count
    return torch.zeros(sms * 8, dtype=torch.int32, device=device)


def _measured(tuning: list, gemm: str, layer: str, batch_invariant: bool, device):
    """Humming's heuristic tuning list with the measured entries of ARC_MOE_TUNING_TABLE spliced in (the same rule as
    DeepSeek's VllmHummingExperts._tunings; resin_models_cuda.moe_tuning). With the setting unset the list is returned
    unchanged and nothing is recorded."""
    from resin_models_cuda import moe_tuning

    table = moe_tuning.table_from_setting()
    if table is None:
        return tuning, None
    from importlib.metadata import version

    applied = moe_tuning.Applied()
    name, humming = torch.cuda.get_device_name(device), version("humming-kernels")
    tuning = moe_tuning.measured_tuning(
        tuning,
        gemm=gemm or "gemm",
        layer=layer,
        batch_invariant=batch_invariant,
        device=name,
        humming=humming,
        table=table,
        applied=applied,
    )
    moe_tuning.warn_if_unused(table, applied, device=name, humming=humming)
    return tuning, applied


class HummingExpertGemm:
    """One projection of a layer's local experts in Humming's layout, run as vLLM's indexed GEMM.

    weight [E, N, K / pack] and scale [E, N, K / group] are row-major expert tensors in vLLM's layout (rows =
    outputs); global_scale [E] is NVFP4's per-expert FP32 scale. shape_n_stacks splits N into the fused projections it
    holds (vLLM passes [N] for one matrix). Humming pads N to 256 and K to 128. The conversion may edit weight and
    scale in place (Humming does for MXFP4), so callers pass copies of tensors they keep. storage, a (weight, scale)
    pair of buffers the caller gives up, receives the prepared tensors where their sizes match, so the model does not
    hold two copies.
    """

    def __init__(
        self,
        weight,
        scale,
        *,
        weight_format: WeightFormat,
        global_scale=None,
        input_format: InputFormat = "bf16",
        shape_n_stacks=None,
        batch_invariant: bool = True,
        stream_k: bool = True,
        storage=None,
        locks=None,
        gemm: str = "",
    ):
        from humming.transform import prepare_and_transform_humming_tensors
        from humming.tune import get_heuristics_config

        num_experts, shape_n = weight.shape[0], weight.shape[1]
        shape_k = weight.shape[2] * (2 if weight_format in ("mxfp4", "nvfp4") else 1)
        self.weight_format, self.input_format = weight_format, input_format
        self.num_experts, self.shape_n, self.shape_k = (
            int(num_experts),
            int(shape_n),
            int(shape_k),
        )
        input_schema = _input_schema(input_format)
        tensors = _checkpoint_tensors(weight_format, weight, scale, global_scale)
        with torch.no_grad():
            weight_schema, tensors = _weight_schema(weight_format).convert_humming(
                tensors=tensors,
                shape_n_stacks=list(shape_n_stacks or [shape_n]),
                shape_k_stacks=[shape_k],
                param_dtype=torch.bfloat16,
                num_experts=num_experts,
            )
            if not input_schema.is_compatible_with(weight_schema, torch.bfloat16):
                raise ValueError(
                    f"Humming cannot run {input_schema} with {weight_schema} on this GPU"
                )
            self.config, prepared = prepare_and_transform_humming_tensors(
                tensors=tensors,
                shape_n=shape_n,
                shape_k=shape_k,
                pad_n_to_multiple=256,
                pad_k_to_multiple=128,
                input_schema=input_schema,
                weight_schema=weight_schema,
                has_bias=False,
                num_experts=num_experts,
                torch_dtype=torch.bfloat16,
                device=weight.device,
            )
        self.weight, self.weight_scale = (
            prepared["weight"],
            prepared.get("weight_scale"),
        )
        if storage is not None:
            self.weight = reuse_storage(storage[0], self.weight)
            if self.weight_scale is not None:
                self.weight_scale = reuse_storage(storage[1], self.weight_scale)
        self.weight_scale_2 = prepared.get("weight_scale_2")
        self.locks = create_locks(weight.device) if locks is None else locks
        self.batch_invariant, self.stream_k = bool(batch_invariant), bool(stream_k)
        # HummingExpertsBase.init_humming_moe with VLLM_HUMMING_USE_F16_ACCUM=0 and the indexed GEMM.
        self.compute_config = json.dumps(
            {
                "use_batch_invariant": self.batch_invariant,
                "use_f16_accum": False,
                "gemm_type": "indexed",
            }
        )
        self.tuning = get_heuristics_config(
            layer_config=self.config,
            use_f16_accum=False,
            use_batch_invariant=self.batch_invariant,
            gemm_type="indexed",
        )
        self.tuning, self.tuning_applied = _measured(
            self.tuning, gemm, self.config.to_str(), self.batch_invariant, weight.device
        )
        if not self.stream_k:
            for _, _, kernel_config in self.tuning:
                kernel_config["use_stream_k"] = False
        self.tuning_json = json.dumps(self.tuning)
        self._compile(weight.device)

    def _compile(self, device):
        """Compile every kernel the tuning list can select, at load. Humming otherwise compiles a list's kernels
        together on first use (the first prefill or graph capture); this is the call humming_forward makes, with the
        same strings, so later calls find them cached (HUMMING_CACHE_DIR keeps the cubins)."""
        from humming.kernel.humming import HummingKernel

        HummingKernel.prepare_kernels(
            self.config.to_str(), self.compute_config, self.tuning_json, device
        )

    def block_size(self, valid_rows: int) -> int:
        """HummingIndexedExperts.prepare_humming_moe_kwargs: the M block of the tuning entry covering valid_rows."""
        for lower, upper, config in self.tuning:
            if lower < valid_rows <= upper:
                return config["block_shape"][0]
        return DEFAULT_BLOCK_M

    def __call__(
        self,
        inputs,
        outputs,
        alignment,
        *,
        top_k: int,
        valid_rows: int,
        input_scale=None,
    ):
        """outputs[route] = inputs[route // top_k] @ W[expert(route)]^T for the routes of alignment
        (moe_align_block_size at block_size(valid_rows)); other output rows are left unset."""
        from humming.forward import humming_forward

        sorted_ids, expert_ids, num_padded = alignment[:3]
        return humming_forward(
            self.config,
            inputs=inputs,
            weight=self.weight,
            weight_scale=self.weight_scale,
            weight_scale_2=self.weight_scale_2,
            input_scale=input_scale,
            outputs=outputs,
            locks=self.locks,
            sorted_ids=sorted_ids,
            expert_ids=expert_ids,
            num_tokens_padded=num_padded,
            top_k=top_k,
            valid_shape_m=valid_rows,
            compute_config=self.compute_config,
            tuning_config=self.tuning_json,
        )


__all__ = [
    "DEFAULT_BLOCK_M",
    "FP8_GROUP_SIZE",
    "HummingExpertGemm",
    "InputFormat",
    "WEIGHT_FORMATS",
    "WeightFormat",
    "create_locks",
    "importable",
    "local_expert_map",
    "moe_align_block_size",
    "reuse_storage",
    "valid_shape_m",
]
