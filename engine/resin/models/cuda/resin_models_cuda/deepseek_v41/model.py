# Base configuration fields adapted from DeepSeek-V4-Flash-0731 (MIT).
"""DeepSeek V4.1's shared-KV/CED and shifted-HC text architecture.

Checkpoint attention, residual, expert, and image semantics live in this
family; checkpoint repository Python is never imported.
"""

import os
from collections.abc import Callable, Sequence
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass, replace
from enum import Enum, auto
from typing import Any, Literal, NamedTuple, cast

import torch
from torch import nn
from torch.nn import functional as F

from resin.backend.balanced_routing import BalancedRoutingMixin
from resin.backend.cuda.context_parallel import ContextParallelTokens
from resin.backend.cuda.parallel import (
    TensorParallelContext,
    TensorParallelLayout,
    TensorShard,
)
from resin.backend.layers import RMSNorm
from resin.backend.loading import prepare_model
from resin_models_cuda.deepseek_v41.attention import (
    NativeRowOverflow,
    fused_attention,
    pack_kv,
    prefill_inputs,
    prefill_native_rows,
    store_attention_kv,
    store_kv,
)
from resin_models_cuda.deepseek_v41.hopper import (
    native_attention_available,
    vllm_prefill_attention,
)
from resin_models_cuda.deepseek_v41.context_parallel import ChunkRows
from resin_models_cuda.deepseek_v41.experts import MoE, MoEWeights, RoutedExperts
from resin_models_cuda.deepseek_v41.hc import (
    FfnParts,
    HCLazyPost,
    materialize,
    mega_transition,
    prenorm,
)
from resin_models_cuda.deepseek_v41.kernels import (
    hc_split_sinkhorn,
)
from resin_models_cuda.deepseek_v41.linear import Linear, SharedExpert
from resin_models_cuda.deepseek_v41.primitives import (
    ParallelEmbedding,
    ParallelHead,
    apply_rotary_emb,
    precompute_freqs_cis,
)


class FfnPath(Enum):
    """Which FFN entry ``Block.forward_ffn`` uses for the rows ``forward_begin`` prepared."""

    # Decode rows after the fused HC transition: the MoE module (decode router).
    FUSED_DECODE = auto()
    # Lazy-HC decode rows whose routed input the HC transition already prepared.
    PREPARED = auto()
    # Lazy-HC prefill rows: the prefill FFN with token ids.
    LAZY = auto()
    # Unfused HC: the prefill FFN, with token ids for prefill rows only; the
    # block then applies the HC expand to the FFN output.
    EXPAND = auto()


class FfnRequest(NamedTuple):
    """One block's FFN input, the path it takes, and what ``forward_end`` needs."""

    value: torch.Tensor
    ids: torch.Tensor | None
    path: FfnPath
    state: Any


class VerifyRows(NamedTuple):
    """Speculative verification rows of a mixed step (``forward_verify``'s inputs)."""

    ids: torch.Tensor  # [decoders, K + 1]: each decoder's anchor, then its drafts
    position: torch.Tensor  # [decoders]: each anchor's position
    graph_seq_len: int
    cache: Any


class PrefillRow(NamedTuple):
    """One prefill row of a mixed step (``forward_prefill``'s inputs)."""

    ids: torch.Tensor  # [1, tokens]
    start_position: int
    cache: Any
    return_hidden: bool = False
    replay_start: int | None = None
    compact_replay: bool = True
    inputs_embeds: torch.Tensor | None = None


def drive_layers_together(
    steps: Sequence[Any],
    ffn: Callable[[Any, list[FfnRequest]], Sequence[torch.Tensor]],
    scopes: Sequence[Callable[[], AbstractContextManager]] | None = None,
) -> list[Any]:
    """Run several ``Transformer._run_layers(..., lockstep=True)`` generators over the same layers.

    Every generator runs up to a layer's FFN; ``ffn(layer, requests)`` then
    answers all of that layer's requests at once (e.g. one MoE call over all
    their rows) and returns the outputs in the same order. ``scopes[i]()`` is
    entered around every resumption of generator ``i``, so each forward's own
    work runs under its own context. Returns every generator's result.
    """
    scopes = scopes or [nullcontext] * len(steps)
    if len(scopes) != len(steps):
        raise ValueError("lockstep forwards need one scope each")

    def resume(index, value=None):
        """(finished, next FFN request or result) of generator ``index``."""
        with scopes[index]():
            try:
                return False, steps[index].send(value)
            except StopIteration as done:
                return True, done.value

    states = [resume(index) for index in range(len(steps))]
    while not any(finished for finished, _ in states):
        layer = states[0][1][0]
        if any(item[0] is not layer for _, item in states):
            raise RuntimeError("lockstep forwards must visit the same layers")
        outputs = ffn(layer, [request for _, (_, request) in states])
        states = [
            resume(index, output)
            for index, output in zip(range(len(steps)), outputs, strict=True)
        ]
    if not all(finished for finished, _ in states):
        raise RuntimeError("lockstep forwards must have the same layers")
    return [result for _, result in states]


@dataclass
class ModelArgs:
    """Checkpoint-owned DeepSeek V4.1 hyperparameters."""

    max_batch_size: int = 4
    max_seq_len: int = 4096
    dtype: Literal["bf16", "fp8"] = "fp8"
    scale_fmt: Literal[None, "ue8m0"] = "ue8m0"
    expert_dtype: Literal[None, "fp4"] = None
    scale_dtype: Literal["fp32", "fp8"] = "fp8"
    vocab_size: int = 129280
    dim: int = 4096
    moe_inter_dim: int = 4096
    n_layers: int = 7
    n_hash_layers: int = 0
    n_mtp_layers: int = 0
    n_heads: int = 64
    # moe
    n_routed_experts: int = 8
    n_shared_experts: int = 1
    n_activated_experts: int = 2
    score_func: Literal["softmax", "sigmoid", "sqrtsoftplus"] = "sqrtsoftplus"
    route_scale: float = 1.0
    swiglu_limit: float = 0.0
    # mqa
    q_lora_rank: int = 1024
    head_dim: int = 512
    rope_head_dim: int = 64
    norm_eps: float = 1e-6
    o_groups: int = 8
    o_lora_rank: int = 1024
    window_size: int = 128
    compress_ratios: tuple[int, ...] = (0, 0, 2, 1, 2, 1, 2, 0)
    # yarn
    compress_rope_theta: float = 40000.0
    original_seq_len: int = 0
    rope_theta: float = 10000.0
    rope_factor: float = 40
    beta_fast: int = 32
    beta_slow: int = 1
    # index
    index_n_heads: int = 64
    index_head_dim: int = 128
    index_topk: int = 512
    # hc
    hc_mult: int = 4
    hc_sinkhorn_iters: int = 20
    hc_eps: float = 1e-6
    # dspark
    dspark_block_size: int = 0
    dspark_noise_token_id: int = 0
    dspark_target_layer_ids: tuple[int, ...] = ()
    dspark_markov_rank: int = 256
    kv_source_layers: tuple[int, ...] = ()
    index_source_layers: tuple[int, ...] = ()
    candidate_source_layer: int = -1
    candidate_topk_blocks: int = 0
    candidate_block_size: int = 8
    engram_layer_ids: tuple[int, ...] = ()
    engram_num_embeddings: tuple[int, ...] = ()
    engram_max_ngram_size: int = 4
    engram_vocab_size: int = 0
    engram_n_heads: int = 8
    engram_head_dim: int = 256
    engram_pad_id: int = 2
    engram_compressed_vocab_size: int = 0
    dspark_n_routed_experts: int = 0
    dspark_n_activated_experts: int = 0
    gate_temp: float = 1.0
    norm_topk_prob: bool = True
    image_token_id: int = 129264
    vision_n_layers: int = 0
    vision_dim: int = 1024
    vision_n_heads: int = 16
    vision_inter_dim: int = 2816
    vision_patch_size: int = 14
    vision_rope_theta: float = 10000.0
    vision_downsample_ratio: int = 3

    def expert_intermediate_shard(self, layout: TensorParallelLayout) -> TensorShard:
        """Partition complete quantization blocks across expert tensor ranks."""

        alignment = 128 if self.expert_dtype == "fp4" or self.dtype == "fp8" else 1
        return layout.aligned_shard(
            self.moe_inter_dim, alignment=alignment, name="moe_inter_dim"
        )


def _lane_m_flag(name: str) -> bool:
    from resin_models_cuda.deepseek_v41.lane_m import flag

    return flag(name)


def router_logits(hidden, weight, row_block=0):
    """FP32 router logits [..., experts].

    ``row_block`` > 0 computes them in fixed blocks of that many (zero-padded) rows.
    cuBLAS picks its FP32 GEMM by row count, and the routing weights then differ in
    the last bit between calls with different row counts (lane M op test,
    ap-gyPxDcC0prfyDnVEDCDEUs). With fixed blocks a row's logits do not depend on
    how many rows share the call, e.g. a context-parallel rank's segment against the
    whole chunk.
    """
    if not row_block:
        return F.linear(hidden.float(), weight.float())
    flat = hidden.reshape(-1, hidden.shape[-1]).float()
    rows = flat.shape[0]
    padded = -(-rows // row_block) * row_block
    if padded != rows:
        flat = F.pad(flat, (0, 0, 0, padded - rows))
    weight = weight.float()
    logits = torch.cat(
        [F.linear(flat[i : i + row_block], weight) for i in range(0, padded, row_block)]
    )
    return logits[:rows].reshape(*hidden.shape[:-1], -1)


class Gate(BalancedRoutingMixin, nn.Module):
    def __init__(self, args):
        super().__init__()
        self.topk, self.dim = args.n_activated_experts, args.dim
        self.weight = nn.Parameter(torch.empty(args.n_routed_experts, args.dim))
        self.bias = nn.Parameter(
            torch.empty(args.n_routed_experts, dtype=torch.float32)
        )
        self.bias_vl = (
            nn.Parameter(torch.empty(args.n_routed_experts, dtype=torch.float32))
            if args.vision_n_layers
            else None
        )
        self.image_token_id = args.image_token_id
        self.temperature, self.route_scale = args.gate_temp, args.route_scale
        self.normalized, self.score_func = args.norm_topk_prob, args.score_func
        # sm90: every row (decode, prefill, mixed) goes through the batch-invariant router kernels.
        self.fused = False
        self.row_block = 0  # router_logits off the sm90 router: 0 = one GEMM over every row

    def forward(self, hidden, input_ids):
        if (
            self.fused
            and self.balanced_routing is None
            and self.score_func == "sqrtsoftplus"
        ):
            return self._route_invariant(hidden, input_ids)
        scores = router_logits(hidden, self.weight, self.row_block) / self.temperature
        scores = (
            scores.softmax(-1)
            if self.score_func == "softmax"
            else scores.sigmoid()
            if self.score_func == "sigmoid"
            else F.softplus(scores).sqrt()
        )
        if self.balanced_routing is not None:
            indices = self.balanced_routing.indices(scores, self.topk)
        else:
            bias = self._row_bias(input_ids)
            indices = (scores + bias).topk(self.topk, dim=-1).indices
            self._probe(hidden, scores + bias, bias)
        weights = scores.gather(-1, indices)
        if self.normalized and self.topk > 1:
            weights = weights / (weights.sum(-1, keepdim=True) + 1e-20)
        return weights * self.route_scale, indices.int()

    def _row_bias(self, input_ids):
        """The selection bias of each row: image tokens select with ``bias_vl``."""
        if self.bias_vl is None or input_ids is None:
            return self.bias
        return torch.where(
            (input_ids == self.image_token_id)[..., None], self.bias_vl, self.bias
        )

    def _route_invariant(self, hidden, input_ids):
        """``router.route``: a row's routing does not depend on the other rows of the call."""
        from resin_models_cuda.deepseek_v41.hopper import probe_enabled
        from resin_models_cuda.deepseek_v41.lane_m import flag
        from resin_models_cuda.deepseek_v41.router import route

        flat = hidden.reshape(-1, hidden.shape[-1])
        selection = (
            flat.new_empty((flat.shape[0], self.weight.shape[0]), dtype=torch.float32)
            if probe_enabled()
            else None
        )
        weights, indices = route(
            hidden,
            self.weight,
            self.bias,
            topk=self.topk,
            temperature=self.temperature,
            route_scale=self.route_scale,
            normalize=self.normalized and self.topk > 1,
            input_ids=input_ids,
            image_bias=self.bias_vl,
            image_token_id=self.image_token_id,
            selection_out=selection,
            gemm=input_ids is not None and flat.shape[0] >= 64 and flag("prefill_router_gemm"),
        )
        if selection is not None:
            self._probe(flat, selection, self._row_bias(input_ids))
        return weights, indices

    def _probe(self, hidden, selection, bias):
        """ARC_DISCRETE_PROBE: the top-k set chosen from ``selection`` (FP32 scores + bias) vs an FP64
        recomputation from the same hidden state."""
        from resin_models_cuda.deepseek_v41.hopper import probe_enabled, probe_selection

        if not probe_enabled():
            return
        exact = F.linear(hidden.double(), self.weight.double()) / self.temperature
        exact = (
            exact.softmax(-1)
            if self.score_func == "softmax"
            else exact.sigmoid()
            if self.score_func == "sigmoid"
            else F.softplus(exact).sqrt()
        )
        experts = selection.shape[-1]
        full = torch.full((len(selection),), experts, device=selection.device)
        probe_selection(
            f"moe_gate_E{experts}",
            selection,
            exact + bias.double(),
            self.topk,
            full,
        )


class Compressor(nn.Module):
    """Checkpoint layout and reference pooling; lowered to PreparedCompressor."""

    def __init__(self, args, layer):
        super().__init__()
        self.layer, self.ratio = layer, args.compress_ratios[layer]
        self.wkv = Linear(
            args.dim,
            args.head_dim,
            dtype=torch.float32 if self.ratio > 1 else torch.bfloat16,
        )
        if self.ratio > 1:
            self.wgate = Linear(args.dim, args.head_dim, dtype=torch.float32)
        self.norm = RMSNorm(args.head_dim, args.norm_eps)

    def forward(self, hidden, positions, cache, *, metadata=None, prefill=False):
        if self.ratio == 1:
            return self.norm(self.wkv(hidden))
        values, scores = self.wkv(hidden.float()), self.wgate(hidden.float())
        vr, sr = cache.compressor_rows(self.layer, positions)
        pool = cache.compressor_values
        pool.index_copy_(0, vr.flatten(), values.reshape(-1, values.shape[-1]))
        pool.index_copy_(0, sr.flatten(), scores.reshape(-1, scores.shape[-1]))
        group = (
            positions[..., None]
            - positions[..., None].remainder(self.ratio)
            + torch.arange(self.ratio, device=hidden.device)
        )
        vr, sr = cache.compressor_rows(self.layer, group)
        latent = (pool[vr] * pool[sr].softmax(-2)).sum(-2).to(hidden.dtype)
        return self.norm(latent)


class Indexer(nn.Module):
    def __init__(self, args, layer, tp):
        super().__init__()
        self.layer, self.ratio = layer, args.compress_ratios[layer]
        self.owns_k = layer in args.kv_source_layers
        self.n_heads, self.local_heads = (
            args.index_n_heads,
            args.index_n_heads // tp.size,
        )
        self.head_dim, self.rope_dim = args.index_head_dim, args.rope_head_dim
        self.topk = args.index_topk
        self.max_kv_len = args.max_seq_len // self.ratio
        self.candidate_source = args.candidate_source_layer
        self.candidate_topk, self.block_size = (
            args.candidate_topk_blocks,
            args.candidate_block_size,
        )
        self.wq_b = Linear(
            args.q_lora_rank,
            args.index_n_heads * args.index_head_dim,
            tensor_parallel=tp,
            axis=0,
        )
        self.weights_proj = Linear(
            args.dim,
            args.index_n_heads,
            dtype=torch.bfloat16,
            tensor_parallel=tp,
            axis=0,
        )
        if self.owns_k:
            self.wk = Linear(args.head_dim, args.index_head_dim, dtype=torch.bfloat16)
            self.k_norm = RMSNorm(args.index_head_dim, args.norm_eps)
        self.allreduce = tp.sum
        self.prefill_weights_proj = self.prefill_wk = None

    def forward(
        self,
        hidden,
        qr,
        latent,
        positions,
        capacity,
        cache,
        freqs,
        runtime,
        *,
        query=None,
        weights=None,
        prefill=False,
    ):
        from resin_models_cuda.deepseek_v41.indexer import paged_index

        query = self.wq_b(qr) if query is None else query
        return paged_index(
            self,
            hidden,
            query,
            latent,
            positions,
            capacity,
            cache,
            freqs,
            runtime,
            prefill=prefill,
            weights=weights,
        )


class Attention(nn.Module):
    freqs_cis: torch.Tensor
    native_row_overflow: torch.Tensor  # This layer's row of Transformer.native_row_overflow.
    project_input: Callable
    project_query: Callable

    def __init__(self, layer, args, tp):
        super().__init__()
        self.layer_id, self.dim, self.head_dim = layer, args.dim, args.head_dim
        self.q_lora_rank, self.rope_head_dim = args.q_lora_rank, args.rope_head_dim
        self.n_local_heads, self.n_local_groups = (
            args.n_heads // tp.size,
            args.o_groups // tp.size,
        )
        self.window_size, self.ratio = args.window_size, args.compress_ratios[layer]
        self.o_lora_rank, self.softmax_scale = args.o_lora_rank, args.head_dim**-0.5
        self.wq_a, self.wkv = (
            Linear(args.dim, args.q_lora_rank),
            Linear(args.dim, args.head_dim),
        )
        self.q_norm, self.kv_norm = (
            RMSNorm(args.q_lora_rank, args.norm_eps),
            RMSNorm(args.head_dim, args.norm_eps),
        )
        self.wq_b = Linear(
            args.q_lora_rank, args.n_heads * args.head_dim, tensor_parallel=tp, axis=0
        )
        self.wo_a = Linear(
            args.n_heads * args.head_dim // args.o_groups,
            args.o_groups * args.o_lora_rank,
            tensor_parallel=tp,
            axis=0,
        )
        self.wo_b = Linear(
            args.o_groups * args.o_lora_rank, args.dim, tensor_parallel=tp, axis=1
        )
        self.attn_sink = nn.Parameter(
            torch.empty(self.n_local_heads, dtype=torch.float32)
        )
        if layer in args.kv_source_layers:
            self.compressor = Compressor(args, layer)
        if layer in args.index_source_layers:
            # Keep the 32-head sparse indexer replicated across attn_tp ranks so every rank
            # produces identical top-k indices with zero index-logit all-reduce.
            self.indexer = Indexer(args, layer, TensorParallelContext())
        self.register_buffer(
            "freqs_cis",
            precompute_freqs_cis(
                args.rope_head_dim,
                args.max_seq_len,
                args.original_seq_len if self.ratio else 0,
                args.compress_rope_theta if self.ratio else args.rope_theta,
                args.rope_factor,
                args.beta_fast,
                args.beta_slow,
            ),
            persistent=False,
        )
        self.prefill_project = self.prefill_query = self.prefill_finish = None
        self.prefill_store_projection = None

    def _project(self, hidden):
        if hasattr(self, "project_input"):
            return self.project_input(hidden)
        return self.q_norm(self.wq_a(hidden)), self.wkv(hidden)

    def _finish(self, output, positions):
        from resin_models_cuda.deepseek_v41.attention import finish_output

        return finish_output(self, output).reshape(*positions.shape, -1)

    def store(self, hidden, positions, cache, *, metadata=None, prefill=False, kv=None):
        metadata = cache.prepare_metadata(positions) if metadata is None else metadata
        positions = metadata.positions
        if kv is None:
            operation = getattr(self, "prefill_store_projection", None) if prefill else None
            kv = (operation if operation is not None else self.wkv)(hidden)
        if hasattr(self, "cos_sin"):
            store_attention_kv(
                self,
                kv,
                positions,
                cache.window_cache(self.layer_id),
                metadata.slot_mapping_store_swa,
            )
            return
        kv = self.kv_norm(kv)
        apply_rotary_emb(kv[..., -self.rope_head_dim :], self.freqs_cis[positions])
        store_kv(
            cache.window_cache(self.layer_id),
            metadata.slot_mapping_store_swa,
            pack_kv(kv),
        )

    def _store_compressed_kv(self, latent, metadata, cache):
        positions = metadata.positions_c[self.ratio]
        if hasattr(self, "cos_sin"):
            store_attention_kv(
                self,
                latent,
                positions,
                cache.compressed_cache(self.layer_id),
                metadata.slot_mapping_store_ca[self.ratio],
                compressed=True,
            )
        else:
            apply_rotary_emb(
                latent[..., -self.rope_head_dim :], self.freqs_cis[positions]
            )
            store_kv(
                cache.compressed_cache(self.layer_id),
                metadata.slot_mapping_store_ca[self.ratio],
                pack_kv(latent, fp4=True),
            )

    def prepare_shared_kv(self, hidden, positions, cache, runtime):
        """Write complete C1 main/index history before consumer queries compact.

        Under row-partitioned CP ``hidden`` is this rank's segment. The compressor
        input is gathered, not its projection: every rank then projects the whole
        chunk at the row count one rank would use, because the BF16 DeepGEMM
        projections round differently at different row counts.
        """
        from resin_models_cuda.deepseek_v41.indexer import store_index_kv

        rows = runtime.get("rows")
        metadata = runtime["metadata"]
        if rows is not None:
            hidden, metadata = rows.gather(hidden), runtime["store_metadata"]
            positions = metadata.positions
        latent = self.compressor(
            hidden, positions, cache, metadata=metadata, prefill=True
        )
        if hasattr(self, "indexer"):
            store_index_kv(
                self.indexer, latent, cache, self.freqs_cis, metadata, prefill=True
            )
        self._store_compressed_kv(latent, metadata, cache)
        runtime.setdefault("full_index_kv_stored", set()).add(self.layer_id)

    def write_chunk(self, hidden, kv, cache, runtime):
        """Row-partitioned CP: write this layer's cache rows for the whole chunk.

        ``hidden`` and ``kv`` hold this rank's segment (possibly no rows). The
        SWA row values and any compressor input are gathered from every rank and
        stored with the whole chunk's metadata, so every rank's pages match.
        """
        rows, metadata = runtime["rows"], runtime["store_metadata"]
        self.store(None, None, cache, metadata=metadata, kv=rows.gather(kv))
        if hasattr(self, "compressor") and self.layer_id not in runtime.get(
            "full_index_kv_stored", ()
        ):
            self.prepare_shared_kv(hidden, None, cache, runtime)

    def forward(
        self,
        hidden,
        positions,
        capacity,
        cache,
        runtime,
        context_parallel=None,
        *,
        prefill=False,
    ):
        metadata = runtime.get("metadata")
        if metadata is None:
            metadata = runtime["metadata"] = cache.prepare_metadata(positions)
        positions = metadata.positions
        # Prefill projection callbacks adapt one sequence to flat graph rows;
        # decode and verification retain their independent batch dimension.
        qr, kv = (
            self.prefill_project if prefill and self.prefill_project else self._project
        )(hidden)
        if prefill and runtime.get("rows") is not None:
            # Row-partitioned CP: write the whole chunk; everything below reads
            # this rank's segment through its own metadata and capacity.
            self.write_chunk(hidden, kv, cache, runtime)
        elif hasattr(self, "cos_sin"):
            store_attention_kv(
                self,
                kv,
                positions,
                cache.window_cache(self.layer_id),
                metadata.slot_mapping_store_swa,
            )
        else:
            kv = self.kv_norm(kv)
            apply_rotary_emb(kv[..., -self.rope_head_dim :], self.freqs_cis[positions])
            store_kv(
                cache.window_cache(self.layer_id),
                metadata.slot_mapping_store_swa,
                pack_kv(kv),
            )
        project_query = (
            self.prefill_query
            if prefill and self.prefill_query
            else getattr(self, "project_query", None)
        )
        projected = project_query(qr) if project_query else self.wq_b(qr)
        query, index_query = (
            projected if isinstance(projected, tuple) else (projected, None)
        )
        latent = (
            self.compressor(
                hidden, positions, cache, metadata=metadata, prefill=prefill
            )
            if hasattr(self, "compressor")
            and self.layer_id not in runtime.get("full_index_kv_stored", ())
            else None
        )
        if hasattr(self, "indexer"):
            runtime["index_source"] = self.layer_id
            runtime["indices"] = self.indexer(
                hidden,
                qr,
                latent,
                positions,
                # Row-partitioned CP keeps the chunk's logits width on every rank,
                # so each row's top-k, equal-score ties included, sees the same
                # buffer as on one rank.
                runtime.get("index_capacity", capacity),
                cache,
                self.freqs_cis,
                runtime,
                query=index_query,
                prefill=prefill,
            )
        if latent is not None:
            self._store_compressed_kv(latent, metadata, cache)
        if context_parallel is not None:
            query, positions = (
                query.index_select(1, context_parallel.token_indices),
                positions.index_select(1, context_parallel.token_indices),
            )
            if not positions.shape[1]:
                return context_parallel.gather(hidden.new_empty(0, self.dim))[None]
        query = query.unflatten(-1, (self.n_local_heads, self.head_dim))
        indices = metadata.kv_swa_index
        if context_parallel is not None:
            indices = indices.index_select(1, context_parallel.token_indices)
        extra_cache = extra_indices = None
        if self.ratio:
            extra_cache = cache.compressed_cache(self.layer_id)
            if not prefill:
                extra_indices = metadata.compressed_indices(
                    runtime["index_source"], self.ratio, runtime["indices"]
                )
                if context_parallel is not None:
                    extra_indices = extra_indices.index_select(
                        1, context_parallel.token_indices
                    )
        vllm_prefill = (
            vllm_prefill_attention(query.device)
            if prefill and context_parallel is None
            else None
        )
        if vllm_prefill is not None:
            # vLLM v0.33.0's Hopper prefill (the default; ARC_HOPPER_ATTN_PREFILL=native keeps K1's native rows): a
            # per-layer BF16 gather of the compressed history and window followed by FlashMLA sparse prefill.
            output = vllm_prefill(self, query, cache, metadata, capacity, runtime)
        elif prefill and native_attention_available(query.device):
            # Hopper K1: prefill reads the native FP8/FP4 cache rows like decode does; no BF16 history gather.
            window_rows, extra_rows = prefill_native_rows(
                self, cache, metadata, capacity, runtime
            )
            if context_parallel is not None:
                window_rows = window_rows.index_select(1, context_parallel.token_indices)
                if extra_rows is not None:
                    extra_rows = extra_rows.index_select(
                        1, context_parallel.token_indices
                    )
            output = fused_attention(
                self,
                query,
                positions,
                cache.window_cache(self.layer_id),
                window_rows,
                extra_cache=extra_cache if extra_rows is not None else None,
                extra_indices=extra_rows,
            )
        elif prefill:
            values, indices = prefill_inputs(self, cache, metadata, capacity, runtime)
            if context_parallel is not None:
                indices = indices.index_select(1, context_parallel.token_indices)
            output = fused_attention(
                self, query, positions, values[:, None], indices, prefill=True
            )
        else:
            output = fused_attention(
                self,
                query,
                positions,
                cache.window_cache(self.layer_id),
                indices,
                extra_cache=extra_cache,
                extra_indices=extra_indices,
            )
        output = (
            self.prefill_finish if prefill and self.prefill_finish else self._finish
        )(output, positions)
        return (
            context_parallel.gather(output.squeeze(0))[None]
            if context_parallel is not None
            else output
        )

    def forward_prefill_middle(
        self,
        hidden,
        kv,
        query,
        index_query,
        index_weights,
        positions,
        capacity,
        cache,
        runtime,
    ):
        """Eager attention middle between coalesced pre_attn and post_attn prefill graphs."""
        metadata = runtime.get("metadata")
        if metadata is None:
            metadata = runtime["metadata"] = cache.prepare_metadata(positions)
        positions = metadata.positions
        if hasattr(self, "cos_sin"):
            store_attention_kv(
                self,
                kv,
                positions,
                cache.window_cache(self.layer_id),
                metadata.slot_mapping_store_swa,
            )
        else:
            kv = self.kv_norm(kv)
            apply_rotary_emb(kv[..., -self.rope_head_dim :], self.freqs_cis[positions])
            store_kv(
                cache.window_cache(self.layer_id),
                metadata.slot_mapping_store_swa,
                pack_kv(kv),
            )
        latent = (
            self.compressor(
                hidden, positions, cache, metadata=metadata, prefill=True
            )
            if hasattr(self, "compressor")
            and self.layer_id not in runtime.get("full_index_kv_stored", ())
            else None
        )
        if hasattr(self, "indexer"):
            runtime["index_source"] = self.layer_id
            runtime["indices"] = self.indexer(
                hidden,
                None,
                latent,
                positions,
                runtime.get("index_capacity", capacity),
                cache,
                self.freqs_cis,
                runtime,
                query=index_query,
                weights=index_weights,
                prefill=True,
            )
        if latent is not None:
            self._store_compressed_kv(latent, metadata, cache)
        query = query.unflatten(-1, (self.n_local_heads, self.head_dim))
        vllm_prefill = vllm_prefill_attention(query.device)
        if vllm_prefill is not None:
            return vllm_prefill(self, query, cache, metadata, capacity, runtime)
        if native_attention_available(query.device):
            window_rows, extra_rows = prefill_native_rows(
                self, cache, metadata, capacity, runtime
            )
            extra_cache = cache.compressed_cache(self.layer_id) if self.ratio else None
            return fused_attention(
                self,
                query,
                positions,
                cache.window_cache(self.layer_id),
                window_rows,
                extra_cache=extra_cache if extra_rows is not None else None,
                extra_indices=extra_rows,
            )
        values, indices = prefill_inputs(self, cache, metadata, capacity, runtime)
        return fused_attention(
            self, query, positions, values[:, None], indices, prefill=True
        )


class Block(nn.Module):
    main_norm: RMSNorm
    main_proj: Linear
    norm: RMSNorm
    markov_head: Any
    confidence_head: Any
    engram: Any
    """Shifted HC: attention consumes the previous FFN's pre-mix."""
    # sm90 fused HC transition, chosen in Transformer.prepare_weights. The class
    # default keeps the reference path for a block built without __init__.
    fused_hc = False
    prefill_hc = False  # the same for prompt rows (RESIN_STACK_PREFILL_HC)
    prefill_pre_attn = None
    prefill_post_attn = None

    def __init__(self, layer, args, tp, ep, etp, engram=None):
        super().__init__()
        self.layer_id, self.args = layer, args
        self.attn = Attention(layer, args, tp)
        moe_args = (
            replace(
                args,
                n_routed_experts=args.dspark_n_routed_experts or args.n_routed_experts,
                n_activated_experts=args.dspark_n_activated_experts
                or args.n_activated_experts,
            )
            if layer >= args.n_layers
            else args
        )
        self.ffn: Any = MoEWeights(
            layer,
            moe_args,
            Gate(moe_args),
            SharedExpert(args, tensor_parallel=tp),
            expert_parallel=ep,
            expert_tensor_parallel=etp,
        )
        self.engram = engram
        self.attn_norm, self.ffn_norm = (
            RMSNorm(args.dim, args.norm_eps),
            RMSNorm(args.dim, args.norm_eps),
        )
        self.prefill_ffn = None
        self.prefill_pre_attn = None
        self.prefill_post_attn = None
        # A runner may bind a coordinated region for the merged FFN of a mixed
        # step (MoE.forward_mixed's ``experts``); None runs it directly.
        self.mixed_ffn = None
        self.lazy_hc = False
        # sm90: fused shifted-HC transitions outside prefill (hc_transition).
        self.fused_hc = False
        for name in ("attn", "ffn"):
            setattr(
                self,
                f"hc_{name}_fn",
                nn.Parameter(
                    torch.empty(
                        (2 + args.hc_mult) * args.hc_mult,
                        args.hc_mult * args.dim,
                        dtype=torch.float32,
                    )
                ),
            )
            setattr(
                self,
                f"hc_{name}_base",
                nn.Parameter(
                    torch.empty((2 + args.hc_mult) * args.hc_mult, dtype=torch.float32)
                ),
            )
            setattr(
                self,
                f"hc_{name}_scale",
                nn.Parameter(torch.empty(3, dtype=torch.float32)),
            )

    def mixes(self, hidden, name):
        mixed = prenorm(hidden, getattr(self, f"hc_{name}_fn"), self.args.norm_eps)
        return hc_split_sinkhorn(
            mixed,
            getattr(self, f"hc_{name}_scale"),
            getattr(self, f"hc_{name}_base"),
            self.args.hc_mult,
            self.args.hc_sinkhorn_iters,
            self.args.hc_eps,
        )

    @staticmethod
    def collapse(hidden, pre):
        return (hidden.float() * pre[..., None]).sum(-2).to(hidden.dtype)

    @staticmethod
    def expand(output, residual, post, comb):
        return (
            post[..., None] * output[..., None, :]
            + (comb[..., None] * residual.unsqueeze(-2)).sum(-3)
        ).to(output.dtype)

    def _fused_transition(
        self, output, residual, post, comb, pre_shift, name, **out_kwargs
    ):
        from resin_models_cuda.deepseek_v41.hopper import fp8_gemm_backend
        from resin_models_cuda.deepseek_v41.lane_m import flag, hc_transition

        args = self.args
        # Lane KF: the value's next block-32 consumers (attention Q-A+KV; the shared expert's W1|W3) run on TileLang,
        # which then takes the cast kernel B writes instead of running act_quant over the same bytes.
        quant = flag("hc_quant") and fp8_gemm_backend() == "tilelang"
        # M9 (RESIN_M_HC_QUANT128): an MoE layer's FFN input also gets vLLM's 128-group cast from the same kernel;
        # vllm_moe.per_token_group_quant_fp8 takes it (hc_transition limits it to decode-sized row counts).
        quant128 = name == "ffn" and flag("hc_quant128") and isinstance(self.ffn, MoE)
        return hc_transition(
            output,
            residual,
            post,
            comb,
            pre_shift,
            getattr(self, f"hc_{name}_fn"),
            getattr(self, f"hc_{name}_scale"),
            getattr(self, f"hc_{name}_base"),
            getattr(self, f"{name}_norm").weight,
            norm_eps=args.norm_eps,
            hc_eps=args.hc_eps,
            iters=args.hc_sinkhorn_iters,
            quant=quant,
            quant128=quant128,
            **out_kwargs,
        )

    def attention_input(self, hidden, pre: HCLazyPost) -> torch.Tensor:
        """This layer's attention input under a pending post-mix (the C1 source reads it for every prompt row)."""
        if self.fused_hc:
            return self._fused_transition(
                hidden, pre.residual, pre.post, pre.comb, pre.pre, "attn"
            )[0]
        return mega_transition(self, hidden, pre, "attn")[0]

    def _forward_fused_hc(self, hidden, pre, attention):
        """Lazy shifted HC with the fused sm90 transition: two kernels per HC boundary."""
        if isinstance(pre, HCLazyPost):
            value, residual, attn_pre, post, comb = self._fused_transition(
                hidden, pre.residual, pre.post, pre.comb, pre.pre, "attn"
            )
        else:
            value, residual, attn_pre, post, comb = self._fused_transition(
                None, hidden, None, None, pre, "attn"
            )
        output = attention(value)
        value, residual, ffn_pre, post, comb = self._fused_transition(
            output, residual, post, comb, attn_pre, "ffn"
        )
        return value, HCLazyPost(residual, ffn_pre, post, comb)

    # The block is split around its FFN so a mixed step can run one FFN call
    # over the rows of several independent forwards: forward_begin runs
    # attention and both HC transitions, forward_ffn the FFN entry of the rows'
    # path, forward_end the post-FFN residual update. forward() composes them.

    def forward_begin(self, hidden, pre, ids, attention, *, prefill=False):
        """Everything before the FFN, as the FFN request of these rows."""
        if self.fused_hc and (not prefill or self.prefill_hc):
            value, state = self._forward_fused_hc(hidden, pre, attention)
            if prefill:
                return FfnRequest(value, ids, FfnPath.LAZY, state)
            return FfnRequest(value, None, FfnPath.FUSED_DECODE, state)
        if self.lazy_hc:
            if isinstance(pre, HCLazyPost):
                value, state = mega_transition(self, hidden, pre, "attn")
            else:
                current_pre, post, comb = self.mixes(hidden, "attn")
                value = self.attn_norm(self.collapse(hidden, pre))
                state = HCLazyPost(hidden, current_pre, post, comb)
            output = attention(value)
            prepared = not prefill
            value, state = mega_transition(
                self, output, state, "ffn", prepare_ffn=prepared
            )
            path = FfnPath.PREPARED if prepared else FfnPath.LAZY
            return FfnRequest(value, ids, path, state)
        residual = hidden
        attn_pre, post, comb = self.mixes(hidden, "attn")
        output = attention(self.attn_norm(self.collapse(hidden, pre)))
        residual = self.expand(output, residual, post, comb)
        ffn_pre, post, comb = self.mixes(residual, "ffn")
        hidden = self.ffn_norm(self.collapse(residual, attn_pre))
        return FfnRequest(
            hidden,
            ids if prefill else None,
            FfnPath.EXPAND,
            (residual, post, comb, ffn_pre),
        )

    def forward_ffn(self, request: FfnRequest) -> torch.Tensor | FfnParts:
        if request.path is FfnPath.FUSED_DECODE:
            from resin_models_cuda.deepseek_v41.lane_m import flag

            if (
                flag("moe_epilogue")
                and isinstance(self.ffn, MoE)
                and not getattr(self.ffn, "fuse_shared_reduce", False)
            ):
                # Lane KF: the next fused HC transition (or materialize) adds the two parts.
                return self.ffn.forward_parts(request.value)
            return self.ffn(request.value, None)
        if request.path is FfnPath.PREPARED:
            return self.ffn.forward_prepared(request.value, None)
        return (self.prefill_ffn or self.ffn)(request.value, request.ids)

    def forward_ffn_merged(
        self, requests: Sequence[FfnRequest]
    ) -> list[torch.Tensor] | None:
        """One MoE call over several forwards' rows; None where they cannot merge.

        Each request keeps its own router (``MoE.forward_mixed``), so routing is
        per-row identical to separate calls; a prepared routed input (lazy-HC
        decode rows) has no router input and does not merge. Without requests
        the call still runs once, with zero rows.
        """
        if not isinstance(self.ffn, MoE) or any(
            request.path is FfnPath.PREPARED for request in requests
        ):
            return None
        return self.ffn.forward_mixed(
            [(request.value, request.ids) for request in requests], self.mixed_ffn
        )

    def forward_end(self, output, request: FfnRequest):
        if request.path is not FfnPath.EXPAND:
            return output, request.state
        residual, post, comb, ffn_pre = request.state
        return self.expand(output, residual, post, comb), ffn_pre

    def forward(self, hidden, pre, ids, attention, *, prefill=False):
        request = self.forward_begin(hidden, pre, ids, attention, prefill=prefill)
        return self.forward_end(self.forward_ffn(request), request)


class MarkovHead(nn.Module):
    def __init__(self, args, tp):
        super().__init__()
        self.embed = ParallelEmbedding(
            args.vocab_size, args.dspark_markov_rank, tensor_parallel=tp
        )
        self.head = ParallelHead(
            args.vocab_size, args.dspark_markov_rank, tensor_parallel=tp
        )

    def forward(self, ids):
        embedded = self.embed(ids)
        return self.head(embedded, full_logits=True), embedded


class ConfidenceHead(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.proj = Linear(input_dim, 1, dtype=torch.float32)

    def forward(self, hidden, markov_embed):
        return self.proj(torch.cat((hidden, markov_embed), -1).float()).squeeze(-1)


class Transformer(nn.Module):
    layers: Sequence[Block]
    mtp: Sequence[Block]
    """The V4.1 model on Engine-owned pages; no per-request Python state."""

    # Context-parallel prefill partition; the constructor sets them.
    cp_partition = "attention"
    cp_min_rows_per_rank = 256

    def __init__(
        self,
        args,
        *,
        tensor_parallel=None,
        parallel_groups=None,
        tokenizer=None,
        engram_placement="device",
        cp_partition="attention",
        cp_min_rows_per_rank=256,
    ):
        """``cp_partition`` applies when the CP group has several ranks.

        ``"attention"`` keeps hidden states, the compressor and the FFN replicated
        and splits query/output projections and sparse attention. ``"rows"`` splits
        every layer by row and gathers only cache-bound values
        (``context_parallel.ChunkRows``); a chunk shorter than
        ``cp_min_rows_per_rank`` rows per rank then runs on one rank.
        """
        super().__init__()
        if engram_placement not in ("device", "host"):
            raise ValueError("engram_placement must be device or host")
        if cp_partition not in ("attention", "rows"):
            raise ValueError("cp_partition must be attention or rows")
        self.cp_partition = cp_partition
        self.cp_min_rows_per_rank = cp_min_rows_per_rank
        tp = tensor_parallel or TensorParallelContext()
        if tp.size > 1 and (args.n_heads % tp.size or args.o_groups % tp.size):
            raise ValueError(f"DeepSeek-V4.1 attn_tp={tp.size} must divide n_heads={args.n_heads} and o_groups={args.o_groups}")
        ep = (
            TensorParallelLayout(
                rank=parallel_groups.ep.local_rank, size=parallel_groups.ep.size
            )
            if parallel_groups
            else tp.layout
        )
        etp = (
            TensorParallelLayout(
                rank=parallel_groups.expert_tp.local_rank,
                size=parallel_groups.expert_tp.size,
            )
            if parallel_groups
            else TensorParallelLayout()
        )
        args.expert_intermediate_shard(etp)
        ep.even_shard(args.n_routed_experts, name="n_routed_experts")
        if args.n_mtp_layers:
            ep.even_shard(args.dspark_n_routed_experts, name="dspark_n_routed_experts")
        self.args, self.parallel_groups, self.tp = args, parallel_groups, tp
        self.embed = ParallelEmbedding(args.vocab_size, args.dim, tensor_parallel=tp)
        self.layers = cast(
            Sequence[Block],
            nn.ModuleList(Block(i, args, tp, ep, etp) for i in range(args.n_layers)),
        )
        self.mtp = cast(
            Sequence[Block],
            nn.ModuleList(
                Block(args.n_layers + i, args, tp, ep, etp)
                for i in range(args.n_mtp_layers)
            ),
        )
        # K1 prefill clamps a row index past its table and flags it here; the runner raises at its host sync.
        blocks = (*self.layers, *self.mtp)
        self.native_row_overflow = NativeRowOverflow(len(blocks))
        for block in blocks:
            block.attn.native_row_overflow = self.native_row_overflow.flags[
                block.layer_id
            ]
        self.norm, self.head = (
            RMSNorm(args.dim, args.norm_eps),
            ParallelHead(args.vocab_size, args.dim, tensor_parallel=tp),
        )
        self.hc_mult = args.hc_mult
        self.vision = None
        if args.vision_n_layers:
            from resin_models_cuda.deepseek_v41.vision import Aligner, ViT

            self.vision, self.aligner = ViT(args), Aligner(args)
            for name in ("image_start", "image_end", "image_newline"):
                self.register_parameter(name, nn.Parameter(torch.empty(args.dim)))
        self.dspark_block_size, self.dspark_noise_token_id = (
            args.dspark_block_size,
            args.dspark_noise_token_id,
        )
        self.target_layer_ids = frozenset(
            args.dspark_target_layer_ids if self.mtp else ()
        )
        self.prefill_boundary = next(
            (
                layer
                for layer in args.kv_source_layers
                if args.compress_ratios[layer] == 1
            ),
            None,
        )
        if args.engram_layer_ids:
            from resin_models_cuda.deepseek_v41.embedding import ShardedEmbeddingLookup
            from resin_models_cuda.deepseek_v41.engram import (
                Engram,
                EngramRuntime,
                NgramHash,
            )

            self.engram_hash = NgramHash(args, tokenizer)
            host = engram_placement == "host"
            lookup = (
                ShardedEmbeddingLookup(
                    parallel_groups.device_domain, args.engram_head_dim
                )
                if not host
                and parallel_groups is not None
                and parallel_groups.device_domain.size > 1
                else None
            )
            for layer in self.layers:
                if layer.layer_id in args.engram_layer_ids:
                    layer.engram = Engram(
                        args, layer.layer_id, lookup=lookup, host=host
                    )
            self.engram_runtime = EngramRuntime(
                {
                    layer.layer_id: layer.engram
                    for layer in self.layers
                    if layer.engram is not None
                }
            )
        else:
            self.engram_hash = None
        if self.mtp:
            first, last = self.mtp[0], self.mtp[-1]
            first.main_proj = Linear(
                args.dim * len(args.dspark_target_layer_ids), args.dim
            )
            first.main_norm = RMSNorm(args.dim, args.norm_eps)
            last.norm = RMSNorm(args.dim, args.norm_eps)
            last.markov_head = MarkovHead(args, tp)
            last.confidence_head = ConfidenceHead(args.dim + args.dspark_markov_rank)

    def prepare_weights(
        self,
        reducer,
        *,
        expert_backend="flashinfer",
        max_tokens=1,
        vllm_moe=False,
        vllm_moe_deterministic=False,
    ):
        from resin_models_cuda.deepseek_v41.engram import Engram

        collective = None
        if expert_backend == "deepgemm":
            from resin_models_cuda.mega_moe import MegaMoeCollective

            if self.parallel_groups is None:
                raise ValueError("DeepGEMM requires explicit parallel groups")
            if self.args.hc_mult != 4 or self.args.dim % 1024:
                raise ValueError(
                    "DeepGEMM shifted HC requires hc_mult=4 and dim divisible by 1024"
                )
            collective = MegaMoeCollective(self.parallel_groups.ep, max_tokens)
            if self.engram_hash is not None:
                # DeepGEMM requires every SM for its persistent grid barriers
                # (get_num_sms_for_mega_moe). Complete NCCL table fetches before
                # entering that grid so resident NCCL kernels cannot block it.
                self.engram_runtime.overlap = False
        elif expert_backend != "flashinfer":
            raise ValueError(f"unknown expert backend: {expert_backend}")

        overlap_stream = None

        def lower(source):
            nonlocal overlap_stream
            if isinstance(source, Engram):
                source.prepare_gate()
            if collective is None and isinstance(source, (Gate, MoEWeights)):
                from resin_models_cuda.deepseek_v41.hopper import is_hopper
                from resin_models_cuda.deepseek_v41.lane_m import flag

                device = source.gate.weight.device if isinstance(source, MoEWeights) else source.weight.device
                if device.type == "cuda" and is_hopper(device):
                    if isinstance(source, Gate):
                        from resin_models_cuda.deepseek_v41.router import CHUNK

                        # The router tiles the hidden dimension in CHUNK columns.
                        source.fused = flag("fused_gate") and source.dim % CHUNK == 0
                    elif flag("shared_overlap"):
                        if overlap_stream is None:
                            overlap_stream = torch.cuda.Stream(device=device)
                        source.decode_overlap_stream = overlap_stream
            if isinstance(source, SharedExpert) and collective is None:
                from resin_models_cuda.deepseek_v41.hopper import is_hopper
                from resin_models_cuda.deepseek_v41.lane_m import flag
                from resin_models_cuda.deepseek_v41.linear import PreparedLinear

                w1, w3 = source.w1, source.w3
                if (
                    flag("fused_shared")
                    and isinstance(w1, PreparedLinear)
                    and isinstance(w3, PreparedLinear)
                    and w1.weight.is_cuda
                    and is_hopper(w1.weight.device)
                ):
                    # One block-32 cast + one GEMM for both halves; identical per-column arithmetic.
                    source.w13 = PreparedLinear(w1, w3)
                    source.w1 = source.w3 = None
            if isinstance(source, Attention):
                from resin_models_cuda.deepseek_v41.attention import prepare_attention

                prepare_attention(source)
            if isinstance(source, Block) and collective is not None:
                source.lazy_hc = True
            if isinstance(source, Block) and collective is None:
                from resin_models_cuda.deepseek_v41.hopper import is_hopper
                from resin_models_cuda.deepseek_v41.lane_m import flag

                source.fused_hc = (
                    flag("fused_hc")
                    and source.hc_attn_fn.is_cuda
                    and is_hopper(source.hc_attn_fn.device)
                )
                source.prefill_hc = source.fused_hc and flag("prefill_hc")
            if isinstance(source, ParallelHead):
                from resin_models_cuda.deepseek_v41.linear import PreparedVocabHead

                return PreparedVocabHead(source)
            if isinstance(source, Linear):
                from resin_models_cuda.deepseek_v41.linear import prepare_linear

                return prepare_linear(source)
            if not isinstance(source, MoEWeights):
                return source
            if collective is not None:
                from resin_models_cuda.deepseek_v41.experts import prepare_mega_moe

                return prepare_mega_moe(source, collective)
            return MoE(
                source,
                RoutedExperts(
                    source,
                    reduce=reducer,
                    block_size=32,
                    scale_fmt="ue8m0",
                    scale_dtype=torch.float8_e8m0fnu,
                    groups=self.parallel_groups,
                    vllm_moe=vllm_moe,
                    vllm_moe_deterministic=vllm_moe_deterministic,
                    distinct_cp_rows=self.cp_partition == "rows",
                ),
            )

        prepare_model(
            self,
            lower,
        )
        # Bind fast NVLink all-reduce to TP4 row-parallel projections (wo_b, embed) when enabled.
        if self.tp.enabled and self.embed.weight.is_cuda:
            from resin_models_cuda.deepseek_v41 import nvlink_allreduce

            tp_reducer = nvlink_allreduce.get_reducer(
                self.tp.process_group,
                device=self.embed.weight.device,
                dtype=torch.bfloat16,
                hidden_dim=self.args.dim,
                rank_group=self.parallel_groups.attn_tp if self.parallel_groups is not None else None,
            )
            if tp_reducer is not None:
                self.embed.allreduce = tp_reducer
                for block in (*self.layers, *self.mtp):
                    if getattr(block.attn.wo_b, "axis", None) == 1:
                        block.attn.wo_b.allreduce = tp_reducer
        self.mtp_wkv = None
        # Like the lowering above, this prepares only the modules present: a
        # partially built model may have no draft stages at all.
        stages = getattr(self, "mtp", ())
        if stages and collective is None:
            from resin_models_cuda.deepseek_v41.hopper import is_hopper
            from resin_models_cuda.deepseek_v41.lane_m import flag
            from resin_models_cuda.deepseek_v41.linear import PreparedLinear

            sources = [layer.attn.wkv for layer in stages]
            if (
                flag("merged_mtp_kv")
                and all(isinstance(item, PreparedLinear) for item in sources)
                and sources[0].weight.is_cuda
                and is_hopper(sources[0].weight.device)
            ):
                self.mtp_wkv = PreparedLinear(*sources)
            if flag("fused_markov") and self.tp.enabled:
                markov = stages[-1].markov_head
                if markov.embed.tensor_parallel.enabled and markov.embed.weight.is_cuda:
                    import torch.distributed as dist

                    local_emb = markov.embed.weight.detach().bfloat16().contiguous()
                    full_emb = torch.empty(
                        (self.tp.size * local_emb.shape[0], local_emb.shape[1]),
                        dtype=torch.bfloat16,
                        device=local_emb.device,
                    )
                    dist.all_gather_into_tensor(
                        full_emb, local_emb, group=markov.embed.tensor_parallel.process_group
                    )
                    markov.register_buffer("_full_embed", full_emb, persistent=False)

    def forward_experts_empty(self, *, stage="target", prefill=False):
        hooks = (
            self.engram_runtime.fetch(None)
            if stage == "target" and self.engram_hash is not None
            else {}
        )
        for layer in self.layers if stage == "target" else self.mtp:
            if layer.engram is not None:
                hooks[layer.layer_id]()
            if prefill:
                weight = self.embed.weight
                operation = layer.prefill_ffn
                if operation is None:
                    raise RuntimeError("empty prefill requires prepared FFN callbacks")
                operation(
                    weight.new_empty((0, self.args.dim)),
                    weight.new_empty((0,), dtype=torch.int64),
                )
            else:
                layer.ffn.forward_empty()

    def _run(self, *args, **kwargs):
        """The target forward: ``_run_layers`` without lockstep never yields."""
        steps = self._run_layers(*args, **kwargs)
        try:
            next(steps)
        except StopIteration as done:
            return done.value
        raise RuntimeError("the target forward yielded outside lockstep")

    def _run_layers(
        self,
        ids,
        positions,
        capacity,
        cache,
        cp=None,
        *,
        prefill=False,
        replay_start=None,
        replay_indices=None,
        inputs_embeds=None,
        lockstep=False,
        stop_at_boundary=False,
    ):
        """The target forward as a generator; returns ``_run``'s result.

        Without ``lockstep`` every layer runs whole (``layer(...)``) and the
        generator never yields. With ``lockstep`` it yields at every layer's
        FFN: ``(layer, FfnRequest)``; the caller sends back that layer's FFN
        output (``layer.forward_ffn(request)`` or an equivalent, e.g. one FFN
        call over several generators' rows).
        """
        metadata = cache.prepare_metadata(positions)
        positions = metadata.positions
        text_mask = (
            ids != self.args.image_token_id
            if prefill and self.vision is not None
            else None
        )
        hashes = (
            self.engram_hash(ids, positions, cache, text_mask)
            if self.engram_hash is not None
            else None
        )
        hooks = self.engram_runtime.fetch(hashes) if hashes is not None else {}
        hidden = self.embed(ids) if inputs_embeds is None else inputs_embeds
        hidden = hidden.unsqueeze(2).repeat(1, 1, self.hc_mult, 1)
        pre = hidden.new_zeros(*ids.shape, self.hc_mult, dtype=torch.float32)
        pre[..., 0] = 1
        runtime, collected = {"metadata": metadata}, []
        for layer in self.layers:
            if (
                prefill
                and replay_start is not None
                and layer.layer_id == self.prefill_boundary
            ):
                from resin_models_cuda.deepseek_v41.yoco import compact_runtime

                # The C1 source observes every producer row. Consumer queries
                # and their residual streams only retain the final rectangle.
                full_value = (
                    layer.attention_input(hidden, pre)
                    if isinstance(pre, HCLazyPost)
                    else layer.attn_norm(Block.collapse(hidden, pre))
                )
                layer.attn.prepare_shared_kv(full_value, positions, cache, runtime)
                del full_value
                if stop_at_boundary and not lockstep:
                    return hidden.new_zeros((1, 1, self.args.dim)), None
                assert replay_indices is not None
                hidden = hidden.index_select(1, replay_indices)
                pre = (
                    HCLazyPost(
                        *(
                            value.index_select(1, replay_indices)
                            for value in (pre.residual, pre.pre, pre.post, pre.comb)
                        )
                    )
                    if isinstance(pre, HCLazyPost)
                    else pre.index_select(1, replay_indices)
                )
                ids = ids.index_select(1, replay_indices)
                if text_mask is not None:
                    text_mask = text_mask.index_select(1, replay_indices)
                runtime = compact_runtime(
                    runtime, replay_indices, swa_start=replay_start
                )
                positions = runtime["metadata"].positions
                if cp is not None:
                    cp = ContextParallelTokens(
                        (ids.shape[1],),
                        cp.group,
                        device=ids.device,
                        distributed=cp.distributed,
                    )
            # Engram and feature taps observe all residual streams. Everywhere
            # else, keep the previous post-mix lazy so the next HC can fuse it.
            if isinstance(pre, HCLazyPost) and (
                layer.engram is not None or layer.layer_id in self.target_layer_ids
            ):
                hidden, pre = materialize(hidden, pre), pre.pre
            if layer.engram is not None:
                assert hashes is not None
                hidden = layer.engram(
                    hidden,
                    token_mask=text_mask,
                    embed_hook=hooks[layer.layer_id],
                    prefill=prefill,
                )
            if layer.layer_id in self.target_layer_ids:
                collected.append(hidden.mean(-2))
            if (
                prefill
                and not lockstep
                and cp is None
                and layer.prefill_pre_attn is not None
                and layer.prefill_post_attn is not None
            ):
                res, attn_pre, post, comb, kv, query, index_query, index_weights, val_keep = (
                    layer.prefill_pre_attn(hidden, pre)
                )
                out_buf = getattr(self, "_prefill_attn_out_buf", None)
                if out_buf is not None:
                    runtime["prefill_attn_out_buf"] = out_buf
                attn_output = layer.attn.forward_prefill_middle(
                    val_keep,
                    kv,
                    query,
                    index_query,
                    index_weights,
                    positions,
                    capacity,
                    cache,
                    runtime,
                )
                hidden, pre = layer.prefill_post_attn(
                    attn_output[0], res, attn_pre, post, comb, ids
                )
                continue
            arguments = (
                hidden,
                pre,
                ids,
                lambda value, layer=layer: layer.attn(
                    value, positions, capacity, cache, runtime, cp, prefill=prefill
                ),
            )
            if not lockstep:
                hidden, pre = layer(*arguments, prefill=prefill)
                continue
            request = layer.forward_begin(*arguments, prefill=prefill)
            output = yield layer, request
            hidden, pre = layer.forward_end(output, request)
        if isinstance(pre, HCLazyPost):
            hidden, pre = materialize(hidden, pre), pre.pre
        return self.norm(Block.collapse(hidden, pre)), torch.cat(
            collected, -1
        ) if collected else None

    def _run_rows(
        self,
        ids,
        positions,
        capacity,
        cache,
        rows,
        *,
        replay_start=None,
        replay_first=None,
        inputs_embeds=None,
        stop_at_boundary=False,
    ):
        """One sequence's prefill call with its rows partitioned over the CP group.

        This rank runs only its segment of the chunk through every layer. Cache
        writes cover the whole chunk (``Attention.write_chunk``). The read side uses
        this segment's metadata, with the capacity ending at the segment's last row,
        which keeps every query causal. A rank without rows still joins each
        layer's gathers and FFN region. Returns the final hidden states and DSpark
        features of every retained row, identical on every rank.

        ``stop_at_boundary``: the chunk holds no row the replay keeps, so it ends
        once the boundary layer wrote its shared history. Returns one zero hidden
        row and no DSpark features; nothing reads either, since no row of the
        chunk is sampled and no later read looks before the replay suffix.
        """
        from resin_models_cuda.deepseek_v41.yoco import (
            compact_metadata,
            compact_runtime,
        )

        store = cache.prepare_metadata(positions)
        positions = store.positions
        text_mask = (
            ids != self.args.image_token_id if self.vision is not None else None
        )
        # Every rank writes the whole chunk's Engram token history; each fetches
        # only its own rows' embeddings.
        hashes = (
            self.engram_hash(ids, positions, cache, text_mask)
            if self.engram_hash is not None
            else None
        )
        local = rows.local_rows > 0
        hooks = (
            self.engram_runtime.fetch(rows.select(hashes) if local else None)
            if hashes is not None
            else {}
        )
        ids, positions = rows.select(ids), rows.select(positions)
        if text_mask is not None:
            text_mask = rows.select(text_mask)
        if not local:
            hidden = self.embed.weight.new_empty((1, 0, self.args.dim))
        elif inputs_embeds is None:
            hidden = self.embed(ids)
        else:
            hidden = rows.select(inputs_embeds)
        hidden = hidden.unsqueeze(2).repeat(1, 1, self.hc_mult, 1)
        pre = hidden.new_zeros(*ids.shape, self.hc_mult, dtype=torch.float32)
        pre[..., 0] = 1
        runtime = {
            "metadata": cache.prepare_metadata(positions) if local else None,
            "store_metadata": store,
            "rows": rows,
            "index_capacity": capacity,
        }
        capacity = capacity - rows.total + rows.stop
        collected = []
        for layer in self.layers:
            if replay_start is not None and layer.layer_id == self.prefill_boundary:
                # The C1 source observes every producer row of the chunk. Each rank
                # then keeps the retained rows of its own segment; none move.
                value = (
                    (
                        layer.attention_input(hidden, pre)
                        if isinstance(pre, HCLazyPost)
                        else layer.attn_norm(Block.collapse(hidden, pre))
                    )
                    if local
                    else hidden.new_empty((1, 0, self.args.dim))
                )
                layer.attn.prepare_shared_kv(value, None, cache, runtime)
                del value
                if stop_at_boundary:
                    return hidden.new_zeros((1, 1, self.args.dim)), None
                kept = rows.retained_local(replay_first)
                index = torch.arange(kept.start, kept.stop, device=ids.device)
                hidden = hidden.index_select(1, index)
                pre = (
                    HCLazyPost(
                        *(
                            value.index_select(1, index)
                            for value in (pre.residual, pre.pre, pre.post, pre.comb)
                        )
                    )
                    if isinstance(pre, HCLazyPost)
                    else pre.index_select(1, index)
                )
                ids = ids.index_select(1, index)
                if text_mask is not None:
                    text_mask = text_mask.index_select(1, index)
                if len(kept):
                    runtime = compact_runtime(runtime, index, swa_start=replay_start)
                    positions = runtime["metadata"].positions
                else:
                    # No read side remains on this rank: keep only what writes use.
                    runtime = {
                        "metadata": None,
                        "swa_start": replay_start,
                        "index_capacity": runtime["index_capacity"],
                        "full_index_kv_stored": runtime.setdefault(
                            "full_index_kv_stored", set()
                        ),
                    }
                runtime["store_metadata"] = compact_metadata(
                    store,
                    torch.arange(replay_first, rows.total, device=ids.device),
                    swa_start=replay_start,
                )
                rows = runtime["rows"] = rows.retain(replay_first)
                local = rows.local_rows > 0
            if not local:
                self._join_layer(layer, hooks, cache, runtime)
                continue
            if isinstance(pre, HCLazyPost) and (
                layer.engram is not None or layer.layer_id in self.target_layer_ids
            ):
                hidden, pre = materialize(hidden, pre), pre.pre
            if layer.engram is not None:
                hidden = layer.engram(
                    hidden,
                    token_mask=text_mask,
                    embed_hook=hooks[layer.layer_id],
                    prefill=True,
                )
            if layer.layer_id in self.target_layer_ids:
                collected.append(hidden.mean(-2))
            hidden, pre = layer(
                hidden,
                pre,
                ids,
                lambda value, layer=layer: layer.attn(
                    value, positions, capacity, cache, runtime, prefill=True
                ),
                prefill=True,
            )
        dim = self.args.dim
        if local:
            if isinstance(pre, HCLazyPost):
                hidden, pre = materialize(hidden, pre), pre.pre
            hidden = self.norm(Block.collapse(hidden, pre))
            main = torch.cat(collected, -1) if collected else None
        else:
            hidden = hidden.new_empty((1, 0, dim))
            main = hidden.new_empty((1, 0, dim * len(self.target_layer_ids)))
        if not self.target_layer_ids:
            main = None
        return rows.gather(hidden), None if main is None else rows.gather(main)

    def _join_layer(self, layer, hooks, cache, runtime):
        """A CP rank without rows in this layer: write the chunk, join the FFN."""
        if layer.engram is not None:
            hooks[layer.layer_id]()
        weight = self.embed.weight
        empty = weight.new_empty((1, 0, self.args.dim))
        layer.attn.write_chunk(
            empty, weight.new_empty((1, 0, self.args.head_dim)), cache, runtime
        )
        if layer.prefill_ffn is None:
            raise RuntimeError("empty prefill requires prepared FFN callbacks")
        layer.prefill_ffn(
            weight.new_empty((0, self.args.dim)),
            weight.new_empty((0,), dtype=torch.int64),
        )

    def _prefill_run_args(
        self,
        input_ids,
        start_position,
        cache,
        *,
        replay_start=None,
        compact_replay=True,
        inputs_embeds=None,
    ):
        """``_run`` positional and keyword arguments of one prefill row."""
        positions = (
            start_position
            + torch.arange(input_ids.shape[1], device=input_ids.device)[None]
        )
        cp = (
            ContextParallelTokens(
                (input_ids.shape[1],),
                self.parallel_groups.cp,
                device=input_ids.device,
                distributed=self.parallel_groups.distributed,
            )
            if self.parallel_groups is not None and self.parallel_groups.cp.size > 1
            else None
        )
        return (
            input_ids,
            positions,
            start_position + input_ids.shape[1],
            cache,
            cp,
        ), dict(
            prefill=True,
            inputs_embeds=inputs_embeds,
            replay_start=replay_start,
            replay_indices=(
                torch.arange(
                    min(max(replay_start - start_position, 0), input_ids.shape[1] - 1)
                    if compact_replay
                    else 0,
                    input_ids.shape[1],
                    device=input_ids.device,
                )
                if replay_start is not None
                else None
            ),
        )

    @torch.inference_mode()
    def forward_prefill(
        self,
        input_ids,
        start_position,
        *,
        cache,
        return_hidden=False,
        replay_start=None,
        compact_replay=True,
        inputs_embeds=None,
    ):
        from resin_models_cuda.deepseek_v41.lane_m import flag as _lane_m_flag

        positions = (
            start_position
            + torch.arange(input_ids.shape[1], device=input_ids.device)[None]
        )
        groups = self.parallel_groups
        if (
            self.cp_partition == "rows"
            and groups is not None
            and groups.cp.size > 1
        ):
            rows = input_ids.shape[1]
            first = None
            if replay_start is not None:
                first = (
                    min(max(replay_start - start_position, 0), rows - 1)
                    if compact_replay
                    else 0
                )
            # Every rank decides this from the plan; with one attention replica no
            # other rank waits in these layers' expert exchanges.
            stop = (
                self.prefill_boundary is not None
                and replay_start is not None
                and compact_replay
                and not return_hidden
                and replay_start >= start_position + rows
                and groups.attn_dp.size == 1
                and _lane_m_flag("skip_placeholder")
            )
            hidden, main = self._run_rows(
                input_ids,
                positions,
                start_position + rows,
                cache,
                ChunkRows.split(
                    rows,
                    groups.cp,
                    distributed=groups.distributed,
                    min_rows=self.cp_min_rows_per_rank,
                ),
                replay_start=replay_start,
                replay_first=first,
                inputs_embeds=inputs_embeds,
                stop_at_boundary=stop,
            )
            return (hidden if return_hidden else self.head(hidden)), main
        args, kwargs = self._prefill_run_args(
            input_ids,
            start_position,
            cache,
            replay_start=replay_start,
            compact_replay=compact_replay,
            inputs_embeds=inputs_embeds,
        )
        stop = (
            self.prefill_boundary is not None
            and replay_start is not None
            and compact_replay
            and not return_hidden
            and replay_start >= start_position + input_ids.shape[1]
            and (groups is None or groups.attn_dp.size == 1)
            and _lane_m_flag("skip_placeholder")
        )
        hidden, main = self._run(*args, **kwargs, stop_at_boundary=stop)
        return (hidden if return_hidden else self.head(hidden)), main

    @torch.inference_mode()
    def forward_decode(self, input_ids, position, graph_seq_len, *, cache):
        hidden, _ = self._run(input_ids, position[:, None], graph_seq_len, cache)
        return self.head(hidden)

    @staticmethod
    def _verify_positions(input_ids, position):
        return position[:, None] + torch.arange(
            input_ids.shape[1], device=input_ids.device
        )

    @torch.inference_mode()
    def forward_verify(self, input_ids, position, graph_seq_len, *, cache):
        positions = self._verify_positions(input_ids, position)
        hidden, main = self._run(input_ids, positions, graph_seq_len, cache)
        return self.head(hidden, full_logits=True), main

    @torch.inference_mode()
    def forward_verify_and_prefill(
        self,
        verify: VerifyRows | None,
        prefill: PrefillRow | None,
        *,
        merge_ffn=True,
        prefill_scope: Callable[[], AbstractContextManager] = nullcontext,
    ):
        """``forward_verify`` and ``forward_prefill`` (one row) in lockstep.

        Every layer runs each given forward's attention and HC transitions as
        its own call would, then answers their FFN requests: with ``merge_ffn``
        as one MoE call over all rows where the block allows it
        (``Block.forward_ffn_merged``), otherwise separately. A missing part
        contributes no rows; with ``merge_ffn`` every layer still makes exactly
        one MoE call, with zero rows when both parts are missing, so ranks of
        one expert-parallel step make the same expert calls whatever rows they
        hold. ``prefill_scope()`` is entered around the prefill row's own work
        only (its layers, separate FFN calls and head), so each forward runs
        under the context its own step uses, e.g. the runner's prefill graph
        scope, whose captured FFN regions require token ids that verify rows
        lack. Returns ``(forward_verify result, forward_prefill result)``, None
        for a missing part.
        """
        steps, scopes = [], []
        if verify is not None:
            steps.append(
                self._run_layers(
                    verify.ids,
                    self._verify_positions(verify.ids, verify.position),
                    verify.graph_seq_len,
                    verify.cache,
                    lockstep=True,
                )
            )
            scopes.append(nullcontext)
        if prefill is not None:
            args, kwargs = self._prefill_run_args(
                prefill.ids,
                prefill.start_position,
                prefill.cache,
                replay_start=prefill.replay_start,
                compact_replay=prefill.compact_replay,
                inputs_embeds=prefill.inputs_embeds,
            )
            if args[4] is not None:
                raise ValueError("mixed steps do not support context-parallel prefill")
            steps.append(self._run_layers(*args, **kwargs, lockstep=True))
            scopes.append(prefill_scope)

        def answer(layer, requests):
            merged = layer.forward_ffn_merged(requests) if merge_ffn else None
            if merged is not None:
                return merged
            outputs = []
            for scope, request in zip(scopes, requests, strict=True):
                with scope():
                    outputs.append(layer.forward_ffn(request))
            return outputs

        if not steps:
            for layer in self.layers:
                answer(layer, [])
            return None, None
        results = iter(drive_layers_together(steps, answer, scopes))
        verify_result = prefill_result = None
        if verify is not None:
            hidden, main = next(results)
            verify_result = self.head(hidden, full_logits=True), main
        if prefill is not None:
            hidden, main = next(results)
            with prefill_scope():
                output = hidden if prefill.return_hidden else self.head(hidden)
            prefill_result = output, main
        return verify_result, prefill_result

    def clear_rejected_speculative_state(
        self, positions, processed_counts, block_length, *, cache
    ):
        # Future rows can remain physically present: causal lengths hide them,
        # and corrected token, compressor and n-gram rows overwrite before use.
        pass

    def _project_main(self, hidden, *, prefill=False):
        operation = getattr(self, "prefill_main_projection", None) if prefill else None
        projection = operation if operation is not None else self.mtp[0].main_proj
        return self.mtp[0].main_norm(projection(hidden))

    def prefill_dspark(self, main_hidden, *, cache):
        hidden = self._project_main(main_hidden, prefill=True)
        positions = torch.arange(hidden.shape[1], device=hidden.device)[None]
        metadata = cache.prepare_metadata(positions)
        for layer in self.mtp:
            layer.attn.store(hidden, positions, cache, metadata=metadata, prefill=True)

    def commit_dspark_main_block(
        self, main_hidden, position, *, cache, valid_tokens=None, prefill=False
    ):
        hidden = self._project_main(main_hidden, prefill=prefill)
        positions = position[:, None] + torch.arange(
            hidden.shape[1], device=hidden.device
        )
        metadata = cache.prepare_metadata(positions, valid_tokens=valid_tokens)
        merged = getattr(self, "mtp_wkv", None)
        if merged is not None and not prefill:
            # One cast + one GEMM for every DSpark stage's KV projection of the same hidden.
            for layer, kv in zip(
                self.mtp,
                merged(hidden).split(self.args.head_dim, dim=-1),
                strict=True,
            ):
                layer.attn.store(hidden, positions, cache, metadata=metadata, kv=kv)
            return
        for layer in self.mtp:
            layer.attn.store(
                hidden, positions, cache, metadata=metadata, prefill=prefill
            )

    def _draft_attention(self, attention, hidden, metadata, cache):
        positions = metadata.positions
        qr, kv = attention._project(hidden)
        query = attention.wq_b(qr).unflatten(
            -1, (attention.n_local_heads, attention.head_dim)
        )
        # Draft keys are transient and bidirectional within this block. They
        # must never overwrite the committed main-hidden history at the anchor.
        if hasattr(attention, "cos_sin"):
            store_attention_kv(
                attention, kv, positions, cache.draft_cache, metadata.draft_slots
            )
        else:
            kv = attention.kv_norm(kv)
            apply_rotary_emb(
                kv[..., -attention.rope_head_dim :], attention.freqs_cis[positions]
            )
            store_kv(cache.draft_cache, metadata.draft_slots, pack_kv(kv))
        output = fused_attention(
            attention,
            query,
            positions,
            cache.window_cache(attention.layer_id),
            metadata.kv_swa_index,
            extra_cache=cache.draft_cache,
            extra_indices=metadata.draft_indices,
        )
        return attention._finish(output, positions)

    @torch.inference_mode()
    def draft(self, anchor_ids, position, *, cache, block_size=None, confidence=False):
        """DSpark's draft tokens after each anchor: ``[rows, block_size]``.

        ``block_size`` (default: the configured block) drafts that many
        positions, at least one. With ``confidence`` the result is
        ``(drafts, confidence)``: see ``draft_confidence``.
        """
        width = self.dspark_block_size if block_size is None else block_size
        if not 0 < width <= self.dspark_block_size:
            raise ValueError("a DSpark draft holds 1 to dspark_block_size tokens")
        ids = anchor_ids.new_full(
            (anchor_ids.shape[0], width), self.dspark_noise_token_id
        )
        ids[:, 0] = anchor_ids.flatten()
        positions = position[:, None] + torch.arange(width, device=anchor_ids.device)
        metadata = cache.prepare_metadata(positions, draft=True)
        hidden = self.embed(ids).unsqueeze(2).repeat(1, 1, self.hc_mult, 1)
        pre = hidden.new_zeros(*ids.shape, self.hc_mult, dtype=torch.float32)
        pre[..., 0] = 1
        for layer in self.mtp:
            hidden, pre = layer(
                hidden,
                pre,
                ids,
                lambda value, layer=layer: self._draft_attention(
                    layer.attn, value, metadata, cache
                ),
            )
        last = self.mtp[-1]
        if isinstance(pre, HCLazyPost):
            hidden, pre = materialize(hidden, pre), pre.pre
        hidden = Block.collapse(hidden, pre)
        previous, outputs = anchor_ids.flatten(), []
        from resin_models_cuda.deepseek_v41.lane_m import flag

        markov = last.markov_head
        fused_tp = (
            flag("fused_markov")
            and hidden.is_cuda
            and self.head.tensor_parallel.enabled
            and markov.embed.tensor_parallel.enabled
            and getattr(markov, "_full_embed", None) is not None
            and hasattr(self.head, "forward_local")
            and markov.head.weight.dtype == torch.bfloat16
        )
        if fused_tp:
            from resin_models_cuda.deepseek_v41.lane_m_draft import markov_step_tp

            local_logits = self.head.forward_local(last.norm(hidden), full_logits=True)
            vocab_offset = markov.embed.vocab_start_idx
            for i in range(width):
                previous = markov_step_tp(
                    local_logits[:, i],
                    markov._full_embed,
                    markov.head.weight,
                    previous,
                    vocab_offset,
                    self.head.tensor_parallel,
                )
                outputs.append(previous)
        else:
            logits = self.head(last.norm(hidden), full_logits=True)
            fused = (
                flag("fused_markov")
                and logits.is_cuda
                and not markov.embed.tensor_parallel.enabled
                and markov.head.weight.dtype == torch.bfloat16
            )
            for i in range(width):
                if fused:
                    from resin_models_cuda.deepseek_v41.lane_m_draft import markov_step

                    previous = markov_step(
                        logits[:, i], markov.embed.weight, markov.head.weight, previous
                    )
                else:
                    bias, _ = markov(previous)
                    previous = (logits[:, i] + bias).argmax(-1)
                outputs.append(previous)
        drafts = torch.stack(outputs, -1)
        if not confidence:
            return drafts
        return drafts, self.draft_confidence(hidden, anchor_ids.flatten(), drafts)

    def draft_confidence(self, hidden, anchors, drafts):
        """DSpark's confidence head: per draft position, the probability that
        the target accepts that draft once it accepted the ones before it.

        As in DeepSeek's reference ``DSparkBlock.forward_head``: the last
        stage's collapsed hidden state (before its norm) next to the Markov
        embedding of the token each draft follows (the anchor, then the
        previous draft), through a sigmoid. ``hidden`` is ``[rows, width,
        dim]``, ``anchors`` ``[rows]`` and ``drafts`` ``[rows, width]``.
        """
        last = self.mtp[-1]
        previous = torch.cat((anchors[:, None], drafts[:, :-1]), dim=1)
        markov_embed = last.markov_head.embed(previous)
        return torch.sigmoid(last.confidence_head(hidden, markov_embed))
