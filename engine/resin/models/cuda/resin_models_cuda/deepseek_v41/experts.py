# Checkpoint expert storage adapted from DeepSeek-V4-Flash-0731 (MIT).
"""Prepare V4.1 checkpoint tensors for the selected complete FFN backend."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from functools import partial
from typing import cast

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from resin.backend.cuda.parallel import TensorParallelContext, TensorParallelLayout
from resin.backend.expert_parallel import ExpertParallelDispatch
from resin.backend.topology import ParallelGroups
from resin_models_cuda.deepseek_v41.context_parallel import rows_are_distinct
from resin_models_cuda.deepseek_v41.gemm import fp4_fused_moe
from resin_models_cuda.deepseek_v41.hc import FfnParts
from resin_models_cuda.deepseek_v41.kernels import act_quant
from resin_models_cuda.deepseek_v41.linear import weight_scale_rows
from resin_models_cuda.mega_moe import MegaMoe, prepare_weights


class ExpertProjection(nn.Module):
    """Checkpoint-shaped dense or packed FP4 expert projection."""

    def __init__(self, input_width, output_width, *, dtype=None, storage=None):
        super().__init__()
        dtype = dtype or torch.bfloat16
        packed = dtype == torch.float4_e2m1fn_x2
        shape = (output_width, input_width // 2 if packed else input_width)
        weight = torch.empty(shape, dtype=dtype) if storage is None else storage[0]
        if tuple(weight.shape) != shape or weight.dtype != dtype:
            raise ValueError("invalid shared expert weight storage")
        self.weight = nn.Parameter(weight)
        if packed:
            scale_shape = (output_width, input_width // 32)
            scale = (
                torch.empty(scale_shape, dtype=torch.float8_e8m0fnu)
                if storage is None
                else storage[1]
            )
            if tuple(scale.shape) != scale_shape or scale.dtype != torch.float8_e8m0fnu:
                raise ValueError("invalid shared FP4 scale storage")
            self.scale = nn.Parameter(scale)
            setattr(self.weight, "scale", self.scale)
        else:
            self.register_parameter("scale", None)

    def forward(self, hidden):
        if self.scale is not None:
            raise RuntimeError(
                "packed expert weights must be prepared before inference"
            )
        return F.linear(hidden.to(self.weight.dtype), self.weight)


class Expert(nn.Module):
    """Named checkpoint projections backed by shared routed-expert buffers."""

    def __init__(self, dim, intermediate, *, dtype=None, swiglu_limit=0, storage=None):
        super().__init__()
        blocks = (None, None, None) if storage is None else storage
        self.w1 = ExpertProjection(dim, intermediate, dtype=dtype, storage=blocks[0])
        self.w2 = ExpertProjection(intermediate, dim, dtype=dtype, storage=blocks[1])
        self.w3 = ExpertProjection(dim, intermediate, dtype=dtype, storage=blocks[2])
        self.swiglu_limit = swiglu_limit

    def forward(self, hidden, weights=None):
        gate, up = self.w1(hidden).float(), self.w3(hidden).float()
        if self.swiglu_limit:
            gate = gate.clamp(max=self.swiglu_limit)
            up = up.clamp(-self.swiglu_limit, self.swiglu_limit)
        value = F.silu(gate) * up
        if weights is not None:
            value = weights * value
        return self.w2(value.to(hidden.dtype))


class MoEWeights(nn.Module):
    """Checkpoint-shaped gate, shared expert and rank-local routed storage."""

    _fused_w13_weight: torch.Tensor
    _fused_w13_scale: torch.Tensor
    _fused_w2_weight: torch.Tensor
    _fused_w2_scale: torch.Tensor
    _fused_output_scales: torch.Tensor
    _fused_clamp_limits: torch.Tensor

    def __init__(
        self,
        layer_id: int,
        args,
        gate,
        shared_experts,
        *,
        expert_parallel: TensorParallelLayout | None = None,
        expert_tensor_parallel: TensorParallelLayout | None = None,
    ):
        super().__init__()
        expert_parallel = expert_parallel or TensorParallelContext().layout
        expert_tensor_parallel = expert_tensor_parallel or TensorParallelLayout()
        self.layer_id = layer_id
        self.dim = args.dim
        owned = expert_parallel.even_shard(
            args.n_routed_experts, name="n_routed_experts"
        )
        self.expert_tensor_parallel = expert_tensor_parallel
        self.expert_intermediate_shard = args.expert_intermediate_shard(
            expert_tensor_parallel
        )
        self.routed_intermediate_size = args.moe_inter_dim
        intermediate = self.expert_intermediate_shard.size
        self.n_routed_experts = args.n_routed_experts
        self.n_local_experts = owned.size
        self.n_activated_experts = args.n_activated_experts
        self.swiglu_limit = args.swiglu_limit
        self.decode_overlap_stream: torch.cuda.Stream | None = None
        self.experts_start_idx = owned.start
        self.experts_end_idx = owned.stop
        # RESIN_M_MOE_PLACEMENT (expert_placement.py): this rank's experts in this layer when they are not the
        # contiguous shard; None keeps [experts_start_idx, experts_end_idx). Local slot i holds expert_ids[i].
        self.expert_placement: tuple[int, ...] | None = None
        if expert_parallel.size > 1 and expert_tensor_parallel.size == 1:
            from resin_models_cuda.deepseek_v41.expert_placement import owned_experts

            placed = owned_experts(
                layer_id,
                experts=args.n_routed_experts,
                ranks=expert_parallel.size,
                rank=expert_parallel.rank,
            )
            if placed is not None and tuple(placed) != tuple(range(owned.start, owned.stop)):
                if len(placed) != owned.size:
                    raise ValueError(f"layer {layer_id}: placement gives {len(placed)} experts, shard is {owned.size}")
                self.expert_placement = tuple(placed)
        self.expert_ids = self.expert_placement or tuple(range(owned.start, owned.stop))
        local_slot = {expert: slot for slot, expert in enumerate(self.expert_ids)}
        self.gate = gate
        self.gate.expert_parallel_size = expert_parallel.size
        expert_dtype = torch.float4_e2m1fn_x2 if args.expert_dtype == "fp4" else None
        self._fused_fp4 = expert_dtype == torch.float4_e2m1fn_x2
        if self._fused_fp4:
            self.register_buffer(
                "_fused_w13_weight",
                torch.empty(
                    self.n_local_experts,
                    2 * intermediate,
                    args.dim // 2,
                    dtype=expert_dtype,
                ),
                persistent=False,
            )
            self.register_buffer(
                "_fused_w13_scale",
                torch.empty(
                    self.n_local_experts,
                    2 * intermediate,
                    args.dim // 32,
                    dtype=torch.float8_e8m0fnu,
                ),
                persistent=False,
            )
            self.register_buffer(
                "_fused_w2_weight",
                torch.empty(
                    self.n_local_experts,
                    args.dim,
                    intermediate // 2,
                    dtype=expert_dtype,
                ),
                persistent=False,
            )
            self.register_buffer(
                "_fused_w2_scale",
                torch.empty(
                    self.n_local_experts,
                    args.dim,
                    intermediate // 32,
                    dtype=torch.float8_e8m0fnu,
                ),
                persistent=False,
            )
            self.register_buffer(
                "_fused_output_scales",
                torch.ones(self.n_local_experts, dtype=torch.float32),
                persistent=False,
            )
            self.register_buffer(
                "_fused_clamp_limits",
                torch.full(
                    (self.n_local_experts,),
                    args.swiglu_limit,
                    dtype=torch.float32,
                ),
                persistent=False,
            )

        def expert_storage(expert_id: int):
            if not self._fused_fp4:
                return None
            local = local_slot[expert_id]
            split = intermediate
            return (
                (
                    self._fused_w13_weight[local, split:],
                    self._fused_w13_scale[local, split:],
                ),
                (
                    self._fused_w2_weight[local],
                    self._fused_w2_scale[local],
                ),
                (
                    self._fused_w13_weight[local, :split],
                    self._fused_w13_scale[local, :split],
                ),
            )

        # ModuleList supports None placeholders at runtime for unowned experts.
        self.experts = cast(
            Sequence[Expert | None],
            nn.ModuleList(
                cast(
                    Iterable[nn.Module],
                    [
                        Expert(
                            args.dim,
                            intermediate,
                            dtype=expert_dtype,
                            swiglu_limit=args.swiglu_limit,
                            storage=expert_storage(i),
                        )
                        if i in local_slot
                        else None
                        for i in range(self.n_routed_experts)
                    ],
                )
            ),
        )
        assert args.n_shared_experts == 1
        self.shared_experts = shared_experts

    def forward(self, *args, **kwargs):
        raise RuntimeError("routed expert weights must be prepared before inference")


class MoE(nn.Module):
    """Architectural gating, routed execution and shared-expert composition."""

    def __init__(self, source: MoEWeights, routed: nn.Module):
        super().__init__()
        self.dim = source.dim
        self.gate = source.gate
        self.shared_experts = source.shared_experts
        self.routed = routed
        self.decode_overlap_stream = source.decode_overlap_stream
        # Under TP4+EP4 on the same rank group, routed_experts (EP4 partial) and shared_experts.w2
        # (TP4 partial) sum locally before ONE single NVLink all-reduce per layer.
        w2 = getattr(self.shared_experts, "w2", None)
        w2_tp = getattr(w2, "tensor_parallel", None)
        self.fuse_shared_reduce = bool(
            getattr(routed, "replicated_group", None) is not None
            and getattr(w2, "axis", None) == 1
            and w2_tp is not None
            and w2_tp.enabled
            and w2_tp.process_group == routed.replicated_group
        )
        if self.fuse_shared_reduce:
            w2.allreduce = lambda tensor: tensor

    def forward_empty(self):
        # The same layout as routed rows (Gate returns FP32 weights): an eager
        # expert exchange sizes its receive buffers by the local dtype.
        hidden = self.gate.weight.new_empty((0, self.dim))
        self.routed(
            hidden,
            torch.empty((0, self.gate.topk), dtype=torch.int32, device=hidden.device),
            torch.empty((0, self.gate.topk), dtype=torch.float32, device=hidden.device),
        )

    def forward(self, x: torch.Tensor, input_ids: torch.Tensor | None) -> torch.Tensor:
        shape = x.size()
        if self.fuse_shared_reduce and not rows_are_distinct():
            y = self._routed_and_shared_fused(x.view(-1, self.dim), input_ids)
            return y.type_as(x).view(shape)
        y, shared = self._routed_and_shared(x.view(-1, self.dim), input_ids)
        y += shared
        return y.type_as(x).view(shape)

    def _routed_and_shared_fused(
        self, x: torch.Tensor, input_ids: torch.Tensor | None
    ) -> torch.Tensor:
        """TP4+EP4: run routed local partial and shared local partial (overlapped in decode), sum locally
        (fused inside _moe_fused_mul_sum_kernel on the Hopper vLLM path), and execute ONE collective all-reduce."""
        main_stream = None
        shared = None
        if self.decode_overlap_stream is not None and input_ids is None:
            main_stream = torch.cuda.current_stream(x.device)
            self.decode_overlap_stream.wait_stream(main_stream)
            with torch.cuda.stream(self.decode_overlap_stream):
                shared = self.shared_experts(x)

        weights, indices = self.gate(
            x, None if input_ids is None else input_ids.flatten()
        )
        if main_stream is None and self.routed.use_vllm and x.shape[0]:
            shared = self.shared_experts(x)
        if shared is not None and self.routed.use_vllm and x.shape[0]:
            if main_stream is not None and not torch.cuda.is_current_stream_capturing():
                shared.record_stream(main_stream)
            partial = self.routed.local_replicated(
                x,
                indices,
                weights,
                residual=shared,
                residual_stream=self.decode_overlap_stream if main_stream is not None else None,
            )
            return self.routed.reduce_replicated(partial, x.dtype)
        partial = self.routed.local_replicated(x, indices, weights)
        if main_stream is None:
            shared = self.shared_experts(x)
        else:
            assert self.decode_overlap_stream is not None
            main_stream.wait_stream(self.decode_overlap_stream)
        assert shared is not None
        if x.shape[0]:
            partial = partial + shared
            return self.routed.reduce_replicated(partial, x.dtype)
        return partial.to(x.dtype)

    def forward_parts(self, x: torch.Tensor) -> FfnParts:
        """Decode rows (lane KF, RESIN_KF_MOE_EPILOGUE): forward(x, None) without its final add. The parts' total()
        is forward's result bit for bit; the next fused HC transition adds them inside its kernel A instead."""
        routed, shared = self._routed_and_shared(x.view(-1, self.dim), None)
        return FfnParts(routed.reshape(*x.shape[:-1], -1), shared.reshape(*x.shape[:-1], -1))

    def _routed_and_shared(
        self, x: torch.Tensor, input_ids: torch.Tensor | None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """(routed rows, shared-expert rows) of x [rows, dim], both ready on the current stream."""
        main_stream = None
        shared = None
        # Decode rows only (input_ids is None): prefill graph regions keep one stream.
        if self.decode_overlap_stream is not None and input_ids is None:
            # The shared expert does not depend on routing, so decode can hide
            # it behind the routed experts and their tensor-parallel reduction.
            main_stream = torch.cuda.current_stream(x.device)
            self.decode_overlap_stream.wait_stream(main_stream)
            with torch.cuda.stream(self.decode_overlap_stream):
                shared = self.shared_experts(x)

        weights, indices = self.gate(
            x, None if input_ids is None else input_ids.flatten()
        )
        y = self.routed(x, indices, weights)
        if main_stream is None:
            shared = self.shared_experts(x)
        else:
            assert self.decode_overlap_stream is not None
            main_stream.wait_stream(self.decode_overlap_stream)
        assert shared is not None
        return y, shared

    def forward_routed(
        self, x: torch.Tensor, indices: torch.Tensor, weights: torch.Tensor
    ) -> torch.Tensor:
        """Routed experts for already routed rows, plus the shared expert.

        Without rows only the routed call (its expert exchange) runs.
        """
        if self.fuse_shared_reduce and not rows_are_distinct():
            if x.shape[0] and self.routed.use_vllm:
                shared = self.shared_experts(x)
                partial = self.routed.local_replicated(x, indices, weights, residual=shared)
                return self.routed.reduce_replicated(partial, x.dtype)
            partial = self.routed.local_replicated(x, indices, weights)
            if x.shape[0]:
                partial = partial + self.shared_experts(x)
                return self.routed.reduce_replicated(partial, x.dtype)
            return partial.to(x.dtype)
        y = self.routed(x, indices, weights)
        if x.shape[0]:
            y += self.shared_experts(x)
        return y.type_as(x)

    def forward_mixed(
        self,
        parts: Sequence[tuple[torch.Tensor, torch.Tensor | None]],
        experts: Callable[[Tensor, Tensor, Tensor], Tensor] | None = None,
    ) -> list[torch.Tensor]:
        """One routed and one shared-expert call over several row groups (mixed steps).

        ``parts`` holds ``(hidden, input_ids)`` per group, as ``forward`` would
        receive them alone. Each group is routed exactly as ``forward`` routes it
        (decode rows have no ``input_ids``; prompt rows pass theirs for the image
        bias), so routing is per-row identical to the separate calls. The routed
        experts and the shared expert then run once over all rows, streaming
        their weights once per layer. Returns each group's output in its input
        shape.
        """
        experts = self.forward_routed if experts is None else experts
        flats = [hidden.reshape(-1, self.dim) for hidden, _ in parts]
        routes = [
            self.gate(flat, None if ids is None else ids.flatten())
            for flat, (_, ids) in zip(flats, parts, strict=True)
        ]
        if not parts:
            device = self.gate.weight.device
            experts(
                torch.empty((0, self.dim), dtype=torch.bfloat16, device=device),
                torch.empty((0, self.gate.topk), dtype=torch.int32, device=device),
                torch.empty((0, self.gate.topk), dtype=torch.float32, device=device),
            )
            return []
        # The layout of a coordinated region (BF16 rows, int32 ids, FP32
        # weights), so every rank calls it with the same layout; the routers
        # already produce it.
        x = torch.cat(flats).to(torch.bfloat16)
        y = experts(
            x,
            torch.cat([indices for _, indices in routes]).to(torch.int32),
            torch.cat([weights for weights, _ in routes]).to(torch.float32),
        )
        return [
            part.view(hidden.shape)
            for part, (hidden, _) in zip(
                y.split([flat.shape[0] for flat in flats]), parts, strict=True
            )
        ]


def replicated_experts(
    local,
    hidden,
    indices,
    weights,
    *,
    num_experts,
    valid_rows,
    group,
    reducer=None,
):
    """The routed sum of rows that every expert rank of ``group`` already holds.

    Each rank runs only its own experts on all rows (``local`` ignores ids it does
    not own) and one all-reduce adds the partial rows, so no row is exchanged and
    nothing is broadcast; the sum is the same on every rank. Rows at or past
    ``valid_rows`` (a device scalar, graph padding) get ids no rank owns and stay
    zero. Every rank must call it with the same row count.
    """
    rows = hidden.shape[0]
    if valid_rows is not None and rows:
        active = torch.arange(rows, device=indices.device) < valid_rows
        indices = torch.where(active[:, None], indices, num_experts)
    partial = local(hidden, indices, weights)
    if rows:
        partial = partial.contiguous()
        if reducer is not None:
            partial = reducer(partial)
        else:
            torch.distributed.all_reduce(partial, group=group)
    return partial if partial.dtype == hidden.dtype else partial.to(hidden.dtype)


class RoutedExperts(nn.Module):
    """Execute a prepared expert shard and return complete local token rows.

    Replicated rows reduce expert-shard outputs. The
    explicit mesh dispatches local rows to their expert owner and all of its
    expert-TP lanes, then combines contributions back into complete origin rows.
    """

    w13_weight: Tensor
    w13_scale: Tensor
    w2_weight: Tensor
    w2_scale: Tensor
    output_scales: Tensor
    clamp_limits: Tensor
    # Execution path, chosen in __init__. The class defaults select the FlashInfer
    # path, so a layer built without __init__ (unit tests) still runs local().
    hopper = False
    native = False
    use_vllm = False
    row_dispatch = None
    replicated_group = None  # replicated_experts' group, else None (dispatch)
    replicated_reducer = None  # optional low-latency NVLink all-reduce for replicated_experts
    replicated_bf16 = False

    def __init__(
        self,
        source: MoEWeights,
        *,
        reduce: Callable[[Tensor], Tensor],
        block_size: int,
        scale_fmt: str | None,
        scale_dtype: torch.dtype,
        groups: ParallelGroups | None = None,
        vllm_moe: bool = False,
        vllm_moe_deterministic: bool = False,
        distinct_cp_rows: bool = False,
    ) -> None:
        super().__init__()
        self.num_experts = source.n_routed_experts
        self.start = source.experts_start_idx
        self.stop = source.experts_end_idx
        self.reduce = reduce
        self.block_size = block_size
        self.scale_fmt = scale_fmt
        self.scale_dtype = scale_dtype
        self.fused = source._fused_fp4
        self.dispatch = (
            ExpertParallelDispatch(
                self.local,
                num_experts=self.num_experts,
                groups=groups,
                # MLA gathers CP query outputs before FFN, so these rows are
                # identical across every rank of one attention-DP replica.
                replication=groups.device_replica,
            )
            if groups is not None
            else None
        )
        # Row-partitioned CP prefill keeps distinct rows on each CP rank, as GPT-OSS
        # does; only attention copies share them. Decode rows stay replicated and
        # use the dispatch above. Both share the cached transports.
        self.row_dispatch = (
            ExpertParallelDispatch(
                self.local,
                num_experts=self.num_experts,
                groups=groups,
                replication=(groups.attn_tp, groups.attn_replication),
            )
            if groups is not None and distinct_cp_rows
            else None
        )
        from resin_models_cuda.deepseek_v41.hopper import is_hopper
        from resin_models_cuda.deepseek_v41.lane_m import flag

        if (
            groups is not None
            and (distinct_cp_rows or groups.attn_tp.size > 1)
            and vllm_moe
            and flag("cp_moe_reduce")
            and groups.device_replica.size == groups.device_domain.size > 1
            and groups.ep.size == groups.device_domain.size
            and groups.expert_tp.size == 1
        ):
            self.replicated_group = groups.device_domain.handle
            self.replicated_bf16 = flag("moe_reduce_bf16")
            from resin_models_cuda.deepseek_v41.nvlink_allreduce import get_reducer

            reduce_dtype = torch.bfloat16 if self.replicated_bf16 else torch.float32
            self.replicated_reducer = get_reducer(
                self.replicated_group,
                device=source.gate.weight.device,
                dtype=reduce_dtype,
                hidden_dim=source.dim,
                rank_group=groups.device_domain,
            )
        self.hopper = self.fused and is_hopper(source._fused_w13_weight.device)
        self.native = False
        if self.hopper:
            from resin_models_cuda.deepseek_v41.hopper import k4_kernel

            self.native = k4_kernel() is not None
            # The runner agrees on vllm_moe across ranks (ARC_HOPPER_MOE=vllm).
            self.use_vllm = vllm_moe
            if self.use_vllm:
                from resin_models_cuda.deepseek_v41.vllm_moe import VllmHummingExperts

                # vLLM v0.33.0's Hopper path (Humming W4A8 indexed GEMMs). It
                # rewrites the expert buffers in place.
                self.vllm_experts = VllmHummingExperts(
                    source._fused_w13_weight,
                    source._fused_w13_scale,
                    source._fused_w2_weight,
                    source._fused_w2_scale,
                    start=self.start,
                    num_experts=self.num_experts,
                    swiglu_limit=source.swiglu_limit,
                    deterministic=vllm_moe_deterministic,
                    local_ids=getattr(source, "expert_placement", None),
                )
        if getattr(source, "expert_placement", None) is not None and not (
            self.use_vllm and self.replicated_group is not None and self.row_dispatch is None
        ):
            # Only the replicated-row vLLM path finds experts through expert_map; the dispatch mesh, the eager
            # paths and the expert-TP layouts assume the contiguous shard [start, stop).
            raise RuntimeError(
                "RESIN_M_MOE_PLACEMENT needs the replicated-row vLLM MoE path (ARC_HOPPER_MOE=vllm, "
                "RESIN_STACK_CP_MOE_REDUCE=1, ep == device domain, no row-partitioned CP prefill); unset it here"
            )
        if self.use_vllm:
            self.local_experts = source.n_local_experts
        elif self.native:
            # sm90 K4: experts stay in the checkpoint layout ([up | gate] rows, packed e2m1, UE8M0 per 32).
            for name in ("w13_weight", "w13_scale", "w2_weight", "w2_scale"):
                self.register_buffer(name, getattr(source, f"_fused_{name}"))
            self.local_experts = source.n_local_experts
        elif self.hopper:
            from resin_models_cuda.deepseek_v41.hopper import prepare_w4a16_experts

            # sm90 stand-in: FlashInfer's SM90 CUTLASS W4A16 MXFP4 MoE. The
            # checkpoint [up | gate] rows are what its SwiGLU consumes.
            prepared = prepare_w4a16_experts(
                source._fused_w13_weight,
                source._fused_w13_scale,
                source._fused_w2_weight,
                source._fused_w2_scale,
            )
            for name, tensor in zip(
                ("w13_weight", "w13_scale", "w2_weight", "w2_scale"),
                prepared,
                strict=True,
            ):
                self.register_buffer(name, tensor)
            local = source.n_local_experts
            device = source._fused_w13_weight.device
            self.register_buffer(
                "swiglu_alpha", torch.ones(local, dtype=torch.float32, device=device)
            )
            self.register_buffer(
                "swiglu_beta", torch.zeros(local, dtype=torch.float32, device=device)
            )
            self.register_buffer("clamp_limits", source._fused_clamp_limits)
            self.local_experts = local
            import os

            # Fidelity experiments (ARC_MOE_INPUT_QUANT): "mxfp8_32" (default) rounds the input as the checkpoint's
            # reference does before every FP4 linear; "fp8_128" as vLLM v0.33 does on Hopper; "none" is pure W4A16.
            self.input_quant = os.environ.get("ARC_MOE_INPUT_QUANT", "mxfp8_32")
            if os.environ.get("ARC_MOE_FAKE_QUANT_INPUT") == "0":
                self.input_quant = "none"
        elif self.fused:
            from resin_models_cuda.deepseek_v41.gemm import (
                prepare_fp4_fused_moe_weights,
            )

            # Adopt the loaded storage; checkpoint Expert wrappers are aliases
            # into these buffers and need not survive runtime preparation.
            for name in ("w13_weight", "w13_scale", "w2_weight", "w2_scale"):
                self.register_buffer(name, getattr(source, f"_fused_{name}"))
            prepare_fp4_fused_moe_weights(
                self.w13_weight, self.w13_scale, self.w2_weight, self.w2_scale
            )
            self.register_buffer("output_scales", source._fused_output_scales)
            self.register_buffer("clamp_limits", source._fused_clamp_limits)
        else:
            self.experts = nn.ModuleList(
                cast("Expert", expert)
                for expert in source.experts[self.start : self.stop]
            )

    def local_replicated(
        self,
        hidden: Tensor,
        indices: Tensor,
        weights: Tensor,
        *,
        residual: Tensor | None = None,
        residual_stream: torch.cuda.Stream | None = None,
    ) -> Tensor:
        """Run local experts for replicated rows (masking padding rows past valid_rows) without all-reduce."""
        rows = hidden.shape[0]
        valid_rows = self.dispatch._valid_rows if self.dispatch is not None else None
        if self.use_vllm and rows:
            out_dtype = (
                hidden.dtype
                if (self.replicated_bf16 and self.replicated_group is not None and not rows_are_distinct())
                or not self.dispatch
                else torch.float32
            )
            fuse_res = (
                residual
                if (residual is not None and residual.shape == hidden.shape)
                else None
            )
            return self.vllm_experts(
                hidden,
                indices,
                weights,
                out_dtype=out_dtype,
                valid_rows=valid_rows,
                residual=fuse_res,
                residual_stream=residual_stream if fuse_res is not None else None,
            )
        if residual_stream is not None:
            torch.cuda.current_stream(hidden.device).wait_stream(residual_stream)
        if valid_rows is not None and rows:
            active = torch.arange(rows, device=indices.device) < valid_rows
            indices = torch.where(active[:, None], indices, self.num_experts)
        out = self.local(hidden, indices, weights)
        return out + residual if residual is not None else out

    def reduce_replicated(self, partial: Tensor, out_dtype: torch.dtype) -> Tensor:
        """All-reduce a local partial sum across replicated_group using NVLink reducer or NCCL."""
        partial = partial.contiguous()
        if self.replicated_reducer is not None:
            partial = self.replicated_reducer(partial)
        else:
            torch.distributed.all_reduce(partial, group=self.replicated_group)
        return partial if partial.dtype == out_dtype else partial.to(out_dtype)

    def forward(self, hidden: Tensor, indices: Tensor, weights: Tensor) -> Tensor:
        if self.row_dispatch is not None and rows_are_distinct():
            return self.row_dispatch(hidden, indices, weights)
        if self.replicated_group is not None:
            return replicated_experts(
                self.local,
                hidden,
                indices,
                weights,
                num_experts=self.num_experts,
                valid_rows=self.dispatch._valid_rows,
                group=self.replicated_group,
                reducer=self.replicated_reducer,
            )
        if self.dispatch is not None:
            return self.dispatch(hidden, indices, weights)
        return self.reduce(self.local(hidden, indices, weights))

    def local(self, hidden, indices, weights):
        if not hidden.shape[0]:
            return torch.zeros_like(
                hidden, dtype=torch.float32 if self.dispatch else hidden.dtype
            )
        if self.use_vllm:
            out_dtype = (
                hidden.dtype
                if (self.replicated_bf16 and self.replicated_group is not None and not rows_are_distinct())
                or not self.dispatch
                else torch.float32
            )
            return self.vllm_experts(
                hidden,
                indices,
                weights,
                out_dtype=out_dtype,
            )
        if self.native:
            from resin_models_cuda.deepseek_v41.hopper import native_moe

            partial = native_moe(hidden, indices, weights, self.w13_weight, self.w13_scale, self.w2_weight,
                                 self.w2_scale, start=self.start)
            return partial if self.dispatch else partial.to(hidden.dtype)
        if self.hopper:
            from resin_models_cuda.deepseek_v41.hopper import w4a16_moe

            partial = w4a16_moe(
                hidden,
                indices,
                weights,
                self.w13_weight,
                self.w13_scale,
                self.w2_weight,
                self.w2_scale,
                self.swiglu_alpha,
                self.swiglu_beta,
                self.clamp_limits,
                start=self.start,
                local=self.local_experts,
                input_quant=self.input_quant,
            )
            return partial.float() if self.dispatch else partial
        quantized, scales = act_quant(hidden, 32, "ue8m0", torch.float8_e8m0fnu)
        partial = fp4_fused_moe(
            quantized,
            scales.view(torch.float8_e4m3fn),
            indices,
            # FlashInfer's routed-MoE ABI requires BF16 routing weights;
            # keep the model/transport contract in FP32 until this boundary.
            weights.bfloat16(),
            self.w13_weight,
            self.w13_scale,
            self.w2_weight,
            self.w2_scale,
            self.output_scales,
            self.clamp_limits,
            num_experts=self.num_experts,
            local_expert_offset=self.start,
            scale_dtype=torch.float8_e8m0fnu,
        )
        return partial.float() if self.dispatch else partial


def mega_gate(gate, hidden, input_ids, active, out, *, ep_rank):
    """Fuse the released gate into the FFN workspace, retaining BF16 weights."""
    import deep_gemm

    routing = gate.balanced_routing
    image_mask = (
        input_ids == gate.image_token_id
        if input_ids is not None and gate.bias_vl is not None
        else None
    )
    deep_gemm.bf16_mega_gate(
        hidden,
        gate.weight,
        gate.topk,
        False,
        0,
        gate.route_scale,
        ep_rank,
        mask=active,
        bias=gate.bias,
        image_bias=gate.bias_vl if image_mask is not None else None,
        image_token_mask=image_mask,
        fix_routing_mask=(
            torch.ones(len(hidden), dtype=torch.bool, device=hidden.device)
            if routing is not None
            else None
        ),
        unmapped_topk_idx=(
            routing.indices(
                gate.weight[:, 0].expand(len(hidden), -1),
                gate.topk,
            )
            if routing is not None
            else None
        ),
        out=out,
    )


@torch.no_grad()
def prepare_mega_moe(source, collective):
    import deep_gemm

    if getattr(source, "expert_placement", None) is not None:
        raise RuntimeError("RESIN_M_MOE_PLACEMENT is not supported by the DeepGEMM mega MoE; unset it")
    gate = source.gate
    if (
        gate.temperature != 1
        or gate.score_func != "sqrtsoftplus"
        or not gate.normalized
        or gate.topk < 2
    ):
        raise ValueError(
            "DeepGEMM requires the normalized sqrtsoftplus gate with temperature 1 and top-k > 1"
        )
    intermediate = source.routed_intermediate_size
    # The checkpoint container shares FlashInfer's [up | gate] backing buffer.
    # DeepGEMM accepts [gate | up] before its eight-row interleaving transform.
    routed_weight = torch.cat(
        (
            source._fused_w13_weight[:, intermediate:].view(torch.int8),
            source._fused_w13_weight[:, :intermediate].view(torch.int8),
        ),
        dim=1,
    )
    routed_scale = torch.cat(
        (
            source._fused_w13_scale[:, intermediate:].float(),
            source._fused_w13_scale[:, :intermediate].float(),
        ),
        dim=1,
    )
    routed = cast(
        tuple[tuple[Tensor, Tensor], tuple[Tensor, Tensor]],
        deep_gemm.transform_weights_for_mega_moe(
            prepare_weights(routed_weight, routed_scale),
            prepare_weights(
                source._fused_w2_weight.view(torch.int8), source._fused_w2_scale
            ),
        ),
    )
    shared = source.shared_experts
    shared_weight = torch.cat((shared.w1.weight, shared.w3.weight))
    shared_scale = torch.cat(
        (weight_scale_rows(shared.w1), weight_scale_rows(shared.w3))
    )
    shared_weights = cast(
        tuple[tuple[Tensor, Tensor], tuple[Tensor, Tensor]],
        deep_gemm.transform_weights_for_mega_moe(
            prepare_weights(shared_weight, shared_scale),
            prepare_weights(shared.w2.weight, weight_scale_rows(shared.w2)),
        ),
    )
    return MegaMoe(
        source.gate,
        collective,
        lambda hidden: act_quant(hidden, 32, "ue8m0", torch.float8_e8m0fnu),
        route=partial(mega_gate, gate, ep_rank=collective.group.local_rank),
        gate_up=routed[0],
        down=routed[1],
        shared_gate_up=shared_weights[0],
        shared_down=shared_weights[1],
        experts=source.n_routed_experts,
        topk=source.n_activated_experts,
        hidden=source.dim,
        intermediate=intermediate,
        clamp=source.swiglu_limit,
    )
