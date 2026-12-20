"""Qwen4 (qwen4_moe) CUDA runner: hyper-connections, PLE, GDN, QSA, FP8 MoE.

Reuses Qwen3.5's runner plumbing (plan validation, sampling, graph replay and
device continuations) with Qwen4's own model, cache atom and attention. No vision.
KV cache is BF16; weights keep the checkpoint's numerics.

A prompt step reads every row in one forward over the packed tokens (``packing``:
varlen GDN scan, per-row conv/n-gram state, per-token page tables) instead of one
forward per row.

Speculative decoding (``speculative_draft_tokens`` = k > 0) drafts with the
checkpoint's own MTP head as a chain. Draft j (j = 0..k-1) is sampled at the same
sampling offset as the target's column j (the offset of its absolute position), so
exact-match verification couples the two draws: every emitted token is the target's
own sample at its position (lossless; the same tokens as ``draft_tokens=0`` given
the same logits). One CUDA graph runs the whole step: k draft samples (k - 1 chained
MTP passes), one T = k + 1 token target verify (GDN through the deferred-commit
kernels, QSA one query per verified token), the acceptance, the commit of the
accepted prefix's state, and one MTP pass over the verified block that rewrites the
drafter's KV with the target's streams and seeds the next step. The host reads the
committed count through the device continuation, one step behind.

Draft length per load: a decode batch drafts whenever it has at most
``speculative_max_batch`` rows. Every prompt step (at any batch size or prefix-hit
context) and every ordinary decode step maintains ``MTP_GROUP`` KV (logical position
``p`` stored at physical ``p + 1``, so prefix checkpoints of length ``L`` share
logical ``0 .. L - 2`` immutably) and ``target_hidden_states`` in ``STATE_GROUP``.
Prefix-cache hits and sequences that temporarily shared a larger decode batch
therefore resume drafting cleanly once their batch fits ``speculative_max_batch``.

Attention: every prompt query that keeps every block (position <=
``(budget/4 + 1) * 4 - 2``) joins one ragged FlashInfer dense causal paged prefill
over the rows' heads. Every other query (all decode steps, prompt tails past the
limit) takes the QSA sparse path, which is the same code eagerly and inside CUDA
graphs; a prompt forward plans its QSA queries once from host positions.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch

from resin import BatchPhase, RunnerConfig
from resin.backend.capacity import plan_cache_capacity
from resin.backend.cuda.completion import CudaContinuation, DeviceAcceptance
from resin.backend.cuda.graphs import (
    CudaGraphMode,
    CudaGraphStep,
    GraphShape,
    resolve_decode_graph_shapes,
)
from resin.backend.cuda.runner import (
    CudaRunner,
    capture_sampling_inputs,
    graph_sample,
    pad_sampling_inputs,
)
from resin.backend.cuda.scoring import format_output, prompt_scores, score_completion
from resin.backend.cuda.slab import graph_scratch_parent_count
from resin.backend.cuda.staging import TensorStager
from resin.backend.speculative import SpeculativeStats
from resin_models_cuda.qwen3_5.attention import PagedAttentionRuntime
from resin_models_cuda.qwen3_5.cuda import Qwen3_5CudaRunner, _Completion, _Feedback
from resin_models_cuda.qwen4.attention import (
    QsaGeometry,
    QsaPromptPart,
    QsaPromptRun,
    QsaShiftedPromptRun,
    QsaSparseRun,
    eager_decode_wrapper,
    graph_buffers,
    sigmoid_gate,
)
from resin_models_cuda.qwen4.cache import (
    MTP_GROUP,
    PAGE_TOKENS,
    STATE_GROUP,
    TARGET_GROUP,
    Qwen4CacheArena,
    Qwen4CacheGeometry,
    Qwen4DeviceCache,
    packed_cache,
    select_rows,
)
from resin_models_cuda.qwen4.checkpoint import (
    DEFAULT_MODEL,
    load_model,
    resolve_model_path,
)
from resin_models_cuda.qwen4.conv_prefill import warmup_conv_prefill
from resin_models_cuda.qwen4.indexing import dense_head_length, state_after
from resin_models_cuda.qwen4.moe_prefill import prefill_mode as moe_prefill_mode
from resin_models_cuda.qwen4.moe_prefill import warmup_moe_prefill
from resin_models_cuda.qwen4.packing import (
    PackedRows,
    PrefillCheckpointCapture,
    PrefillCheckpoints,
    draft_prefill_plan,
)
from resin_models_cuda.qwen4.pdl import decode_pdl
from resin_models_cuda.qwen4.prefill_graphs import (
    PrefillLayerGraphs,
    activation_reserve_use,
    region_buffer_bytes,
)
from resin_models_cuda.qwen4.qsa_decode import decode_mode as qsa_decode_mode
from resin_models_cuda.qwen4.qsa_decode import split_max_rows as qsa_split_max_rows
from resin_models_cuda.qwen4.qsa_prefill import prefill_mode as qsa_prefill_mode
from resin_models_cuda.qwen4.qsa_prefill import warmup_qsa_prefill, warmup_topk_radix

if TYPE_CHECKING:
    from resin import BatchPlan, ForwardOutput

_LOG = logging.getLogger(__name__)
_CACHE_WORKSPACE_BYTES = 512 * 1024**2
# Breakable prompt graphs capture MoE/HC intermediates up to prefill_chunk_size in a
# shared graph pool; eager prefill only needs reserve for decode/speculative graphs.
_ACTIVATION_RESERVE_BYTES = 6 * 1024**3
_EAGER_PREFILL_ACTIVATION_RESERVE_BYTES = int(2.5 * 1024**3)
_QSA_WORKSPACE_BYTES = 128 * 1024**2
SPEC_MAX_BATCH_ENV = "RESIN_QWEN4_SPEC_MAX_BATCH"
INTERIOR_CHECKPOINT_ENV = "RESIN_QWEN4_INTERIOR_CHECKPOINT"


def interior_checkpoint_from_env() -> bool:
    """``RESIN_QWEN4_INTERIOR_CHECKPOINT=1`` materializes prompt-boundary state snapshots
    inside one prefill forward, removing the separate tail-split prefill step."""
    raw = os.environ.get(INTERIOR_CHECKPOINT_ENV, "0").strip()
    if raw not in {"0", "1"}:
        raise ValueError(f"{INTERIOR_CHECKPOINT_ENV} must be 0 or 1, got {raw!r}")
    return raw == "1"


def speculative_max_batch_from_env(draft_tokens: int) -> int | None:
    """The largest decode batch that drafts (``RESIN_QWEN4_SPEC_MAX_BATCH``).

    Required (a positive integer) when ``draft_tokens`` > 0 and refused otherwise:
    there is no silent default for which loads speculate."""
    text = os.environ.get(SPEC_MAX_BATCH_ENV)
    if not draft_tokens:
        if text is not None:
            raise ValueError(f"{SPEC_MAX_BATCH_ENV} is set but draft_tokens is 0")
        return None
    if text is None:
        raise ValueError(f"draft_tokens={draft_tokens} needs {SPEC_MAX_BATCH_ENV}")
    try:
        value = int(text)
    except ValueError:
        raise ValueError(f"{SPEC_MAX_BATCH_ENV}={text!r} is not an integer") from None
    if value <= 0:
        raise ValueError(f"{SPEC_MAX_BATCH_ENV}={text!r} must be positive")
    return value


@dataclass(slots=True)
class _DraftStep:
    drafts: torch.Tensor  # [B, k]
    targets: torch.Tensor  # [B, k + 1]
    logits: torch.Tensor  # [B, k + 1, V]
    acceptance: DeviceAcceptance
    next_seed: torch.Tensor  # [B, H + hc * H]: MTP mixed hidden, then multi stream


class _Attention:
    """What a Qwen4 attention layer calls for QSA: one sparse run and its block rotary."""

    def __init__(self, *, sparse: QsaSparseRun, rotary, split: bool, split_rows: int | None, pdl: bool):
        self.sparse, self.rotary = sparse, rotary
        self.split, self.split_rows, self.pdl = split, split_rows, pdl

    def run_gated(self, layer, query, gate, index_query, norm_weight, eps):
        """``attention(query) * sigmoid(gate)`` as [B, T, H * D]: the split-KV kernels
        (always for shifted MTP storage, and for target when RESIN_QWEN4_QSA_DECODE=split
        up to RESIN_QWEN4_QSA_SPLIT_MAX_ROWS query rows) or FlashInfer then the PyTorch gate."""
        batch, tokens, heads, dim = query.shape
        if self.sparse.shift == 0 and (
            not self.split or (self.split_rows is not None and batch * tokens > self.split_rows)
        ):
            return sigmoid_gate(self.run(layer, query, index_query, norm_weight, eps), gate)
        output = self.sparse.decode_gated(
            layer,
            query.reshape(batch * tokens, heads, dim),
            gate.reshape(batch * tokens, heads, dim),
            index_query.reshape(batch * tokens, *index_query.shape[2:]),
            norm_weight,
            eps,
            *self.rotary,
            pdl=self.pdl,
        )
        return output.view(batch, tokens, heads * dim)

    def run(self, layer, query, index_query, norm_weight, eps):
        batch, tokens, heads, dim = query.shape
        cos, sin = self.rotary
        output = self.sparse.run(
            layer,
            query.reshape(batch * tokens, heads, dim),
            index_query.reshape(batch * tokens, *index_query.shape[2:]),
            norm_weight,
            eps,
            cos,
            sin,
        )
        return output.view(batch, tokens, heads, dim)


def _contiguous_slice(tokens: list[int]) -> slice | None:
    """Return slice(first, stop) when ``tokens`` is a non-empty contiguous ascending range, else None."""
    if not tokens:
        return None
    first = tokens[0]
    if tokens[-1] - first + 1 == len(tokens) and all(
        token == first + idx for idx, token in enumerate(tokens)
    ):
        return slice(first, first + len(tokens))
    return None


class _PackedAttention:
    """Attention of one packed prompt forward ([1, T] queries over many rows).

    ``dense`` is one ragged FlashInfer prefill over every row's dense head
    (``dense_tokens``, or None when every token is dense); ``sparse`` is
    (token indices, ``QsaPromptRun`` / ``QsaShiftedPromptRun``) over every
    remaining query, or None.
    """

    def __init__(
        self,
        dense,
        dense_tokens: torch.Tensor | None,
        sparse,
        *,
        dense_slice: slice | None = None,
        sparse_slice: slice | None = None,
    ) -> None:
        if dense is None and sparse is None:
            raise ValueError("packed attention has no rows")
        if dense is None and dense_tokens is not None:
            raise ValueError("dense token indices without a dense plan")
        self.dense, self.dense_tokens, self.sparse = dense, dense_tokens, sparse
        self.dense_slice = dense_slice
        self.sparse_slice = sparse_slice

    def run_gated(self, layer, query, gate, index_query, norm_weight, eps):
        if self.sparse is not None and isinstance(self.sparse[1], QsaShiftedPromptRun):
            tokens, sparse = self.sparse
            output = query.new_empty((query.shape[1], query.shape[2] * query.shape[3]))
            if self.dense is not None:
                selected_q = query[0].index_select(0, self.dense_tokens)[None]
                selected_g = gate[0].index_select(0, self.dense_tokens)[None]
                output.index_copy_(
                    0,
                    self.dense_tokens,
                    sigmoid_gate(self.dense.run(selected_q, layer), selected_g)[0],
                )
            part = sparse.run_gated(
                layer,
                query[0].index_select(0, tokens),
                gate[0].index_select(0, tokens),
                index_query[0].index_select(0, tokens),
                norm_weight,
                eps,
            )
            output.index_copy_(0, tokens, part)
            return output[None]
        if self.sparse is not None and getattr(self.sparse[1], "fused", False):
            tokens, sparse = self.sparse
            total = query.shape[1]
            if self.dense is None and self.sparse_slice == slice(0, total):
                return sparse.run_gated(
                    layer, query[0], gate[0], index_query[0], norm_weight, eps
                )[None]
            out = query.new_empty((1, total, query.shape[2] * query.shape[3]))
            if self.dense is not None:
                if self.dense_slice is not None:
                    ds = self.dense_slice
                    out[0, ds] = sigmoid_gate(self.dense.run(query[:, ds], layer), gate[:, ds])[0]
                else:
                    sel_q = query[0].index_select(0, self.dense_tokens)[None]
                    sel_g = gate[0].index_select(0, self.dense_tokens)[None]
                    out[0].index_copy_(
                        0,
                        self.dense_tokens,
                        sigmoid_gate(self.dense.run(sel_q, layer), sel_g)[0],
                    )
            if self.sparse_slice is not None:
                ss = self.sparse_slice
                sparse.run_gated(
                    layer,
                    query[0, ss],
                    gate[0, ss],
                    index_query[0, ss],
                    norm_weight,
                    eps,
                    out=out[0, ss],
                )
            else:
                part = sparse.run_gated(
                    layer,
                    query[0].index_select(0, tokens),
                    gate[0].index_select(0, tokens),
                    index_query[0].index_select(0, tokens),
                    norm_weight,
                    eps,
                )
                out[0].index_copy_(0, tokens, part)
            return out
        return sigmoid_gate(self.run(layer, query, index_query, norm_weight, eps), gate)

    def run(self, layer, query, index_query, norm_weight, eps):
        if self.dense is not None and self.dense_tokens is None and self.sparse is None:
            return self.dense.run(query, layer)
        output = torch.empty_like(query[0])
        if self.dense is not None:
            selected = query[0].index_select(0, self.dense_tokens)[None]
            output.index_copy_(0, self.dense_tokens, self.dense.run(selected, layer)[0])
        if self.sparse is not None:
            tokens, sparse = self.sparse
            part = sparse.run(
                layer,
                query[0].index_select(0, tokens),
                index_query[0].index_select(0, tokens),
                norm_weight,
                eps,
            )
            output.index_copy_(0, tokens, part)
        return output[None]


class Qwen4CudaRunner(Qwen3_5CudaRunner):
    """Qwen4-35B-A3B text runner (single GPU)."""

    page_size = PAGE_TOKENS

    def __init__(
        self,
        model: str | Path = DEFAULT_MODEL,
        *,
        revision: str | None = None,
        max_seq_len: int | None = None,
        max_batch_size: int = 16,
        prefill_chunk_size: int = 8192,
        speculative_draft_tokens: int = 0,
        speculative_max_batch: int | None = None,
        device: str | torch.device,
        gpu_memory_utilization: float = 0.85,
        cache_slab_capacity: int | None = None,
        cuda_graph_prefill: str = "disabled",
        cuda_graph_decode: str = "full",
        cuda_graph_decode_shapes: object | None = None,
    ) -> None:
        if type(max_batch_size) is not int or max_batch_size <= 0:
            raise ValueError("max_batch_size must be a positive integer")
        if type(prefill_chunk_size) is not int or prefill_chunk_size <= 0:
            raise ValueError("prefill_chunk_size must be a positive integer")
        if not 0.0 < gpu_memory_utilization < 1.0:
            raise ValueError("gpu_memory_utilization must be between zero and one")
        if cuda_graph_prefill not in ("disabled", "breakable"):
            raise ValueError("Qwen4 cuda_graph_prefill must be 'disabled' or 'breakable'")
        if type(speculative_draft_tokens) is not int or speculative_draft_tokens < 0:
            raise ValueError("speculative_draft_tokens must be a non-negative integer")
        drafting = speculative_draft_tokens > 0
        if drafting != (speculative_max_batch is not None):
            raise ValueError("speculative_max_batch is required exactly when drafting")
        if drafting and (
            type(speculative_max_batch) is not int
            or not 0 < speculative_max_batch <= max_batch_size
        ):
            raise ValueError("speculative_max_batch must be in [1, max_batch_size]")
        CudaRunner.__init__(
            self,
            device=device,
            label="Qwen4",
            kv_cache_dtype="bfloat16",
            cuda_graph_prefill=cuda_graph_prefill,
            cuda_graph_decode=cuda_graph_decode,
        )
        torch.cuda.set_device(self.device)
        if torch.cuda.get_device_capability(self.device)[0] < 9:
            raise RuntimeError("Qwen4CudaRunner requires Hopper or newer CUDA")
        self.parallel_groups = None
        self.prefill_chunk_size = prefill_chunk_size
        self.model_path = resolve_model_path(model, revision)
        self._model, self.config, self.raw_config = load_model(
            self.model_path, device=self.device, include_mtp=drafting
        )
        self._configure_parallel_graphs(self._model, None)
        config = self.config
        self.attention_config = config
        self.speculative_draft_tokens = speculative_draft_tokens
        self.speculative_max_batch = speculative_max_batch
        # Per-sequence drafter seed: MTP mixed hidden [H] then multi stream [hc * H].
        self._seed_width = config.hidden_size + config.hc_hidden_size
        self.fp8_weights = None
        self.weight_quantization = "checkpoint-fp8-routed-experts"
        self.nvfp4_backend = None
        selected = config.max_position_embeddings if max_seq_len is None else max_seq_len
        if type(selected) is not int or selected <= 0:
            raise ValueError("max_seq_len must be a positive integer")
        if selected > config.max_position_embeddings:
            raise ValueError("max_seq_len exceeds the checkpoint context length")
        self.max_seq_len = selected
        self.max_batch_size = max_batch_size
        self.vocab_size = config.vocab_size
        self.eos_token_id = config.eos_token_id
        self._speculation = SpeculativeStats(speculative_draft_tokens)
        self._media_features = {}
        self._drafts, self._draft_hidden = {}, {}
        # GDN deferred-commit buffer of the verify block (drafting batches only).
        self._pending = (
            torch.empty(
                (
                    config.linear_layer_count,
                    speculative_max_batch,
                    speculative_draft_tokens,
                    config.linear_num_value_heads,
                    config.linear_key_head_dim + config.linear_value_head_dim + 2,
                ),
                dtype=torch.float32,
                device=self.device,
            )
            if drafting
            else None
        )
        self._verify_offsets = torch.arange(speculative_draft_tokens + 1, device=self.device)
        self._graph_device_caches: dict[GraphShape, Qwen4DeviceCache] = {}
        self._graph_attention = {}
        # Per-shape graph outputs, ordinary decode ("decode") and drafting steps
        # ("speculative") apart: both modes can hold the same shape.
        self._graph_acceptance: dict[GraphShape, DeviceAcceptance] = {}
        self._graph_logits: dict[GraphShape, torch.Tensor] = {}
        self._graph_next_hidden = {}
        self._feedback_graph_inputs = {}
        self._spec_acceptance: dict[GraphShape, DeviceAcceptance] = {}
        self._spec_logits: dict[GraphShape, torch.Tensor] = {}
        self._spec_next_seed: dict[GraphShape, torch.Tensor] = {}
        self._spec_feedback_inputs: dict[GraphShape, dict[str, object]] = {}
        self._graph_rotary = {}
        self._continuation = CudaContinuation()

        # Precomputed block-start rotary table [max_blocks, rotary_dim] BF16 (~8.4 MiB at 131k ctx).
        max_blocks = self.max_seq_len // config.indexer_compress_ratio + 1
        block_starts = torch.arange(max_blocks, device=self.device) * config.indexer_compress_ratio
        self._block_cos, self._block_sin = self._model.language_model.rotary(
            block_starts, torch.bfloat16
        )

        self.cache_geometry = Qwen4CacheGeometry.from_config(config, include_mtp=drafting)
        torch.cuda.synchronize(self.device)
        torch.cuda.empty_cache()
        free_memory, total_memory = torch.cuda.mem_get_info(self.device)
        reserved = 1 + graph_scratch_parent_count(self.cache_geometry.packings, max_batch_size)
        # Prompt graph regions' static buffers are planned on top of the activation reserve.
        # Their captures' intermediates (one region at the largest bucket: the pool is shared
        # and captured largest first) are counted inside the reserve; capture_cuda_graphs
        # measures what the captures took against it and refuses to serve past it.
        region_bytes = (
            region_buffer_bytes(config, prefill_chunk_size)
            if cuda_graph_prefill == "breakable"
            else 0
        )
        self._activation_reserve_bytes = (
            _ACTIVATION_RESERVE_BYTES
            if cuda_graph_prefill == "breakable"
            else _EAGER_PREFILL_ACTIVATION_RESERVE_BYTES
        )
        capacity = plan_cache_capacity(
            total_memory,
            free_memory,
            gpu_memory_utilization,
            self.cache_geometry.slab_bytes,
            reserved_parent_count=reserved,
            overhead_bytes=_CACHE_WORKSPACE_BYTES
            + _QSA_WORKSPACE_BYTES
            + self._activation_reserve_bytes
            + region_bytes,
        )
        slab_capacity = capacity.parent_capacity
        if cache_slab_capacity is not None:
            slab_capacity = min(slab_capacity, cache_slab_capacity)
        self.cache_capacity_plan = replace(
            capacity,
            parent_capacity=slab_capacity,
            allocation_bytes=(slab_capacity + capacity.reserved_parent_count)
            * capacity.bytes_per_parent,
        )
        self._free_at_plan = free_memory
        self._planned_bytes = (
            self.cache_capacity_plan.allocation_bytes
            + _CACHE_WORKSPACE_BYTES
            + _QSA_WORKSPACE_BYTES
            + region_bytes
        )
        ple_summary = [
            (
                layer_id,
                "pinned-host-UVA"
                if self._model.language_model.layers[layer_id].ple.ple_embedding.is_cpu_offloaded
                else str(self._model.language_model.layers[layer_id].ple.ple_embedding.table.device),
                tuple(self._model.language_model.layers[layer_id].ple.ple_embedding.table.shape),
                self._model.language_model.layers[layer_id].ple.ple_embedding.table.nbytes
                / 1024**3,
            )
            for layer_id in config.ple_layers
        ]
        _LOG.warning(
            "Qwen4 memory plan: free_at_plan=%.2f GiB, cache_budget=%.2f GB (%.2f GiB), "
            "slabs=%d (+%d reserved, %.2f GB alloc), activation_reserve=%.2f GiB, PLE=%s",
            free_memory / 1024**3,
            self.cache_capacity_plan.cache_budget_bytes / 1e9,
            self.cache_capacity_plan.cache_budget_bytes / 1024**3,
            self.cache_capacity_plan.parent_capacity,
            self.cache_capacity_plan.reserved_parent_count,
            self.cache_capacity_plan.allocation_bytes / 1e9,
            self._activation_reserve_bytes / 1024**3,
            ple_summary,
        )
        self.cache_layout = self.cache_geometry.layout(slab_capacity)
        self._cache = Qwen4CacheArena(
            self.device, self.cache_layout, self.cache_geometry, max_batch_size=max_batch_size
        )
        self._configure_cache_binding(self._cache.binding)
        self.softmax_scale = config.head_dim**-0.5
        self._attention = PagedAttentionRuntime(
            self.device,
            num_attention_heads=config.num_attention_heads,
            num_key_value_heads=config.num_key_value_heads,
            head_dim=config.head_dim,
            workspace_bytes=_CACHE_WORKSPACE_BYTES,
        )
        block = config.indexer_compress_ratio
        self.qsa = QsaGeometry(
            block=block,
            top_blocks=config.indexer_budget // block,
            index_dim=config.indexer_head_dim,
            softmax_scale=self.softmax_scale,
            num_heads=config.num_attention_heads,
            num_kv_heads=config.num_key_value_heads,
            head_dim=config.head_dim,
            # A KV unit is 128 tokens of keys then 128 of values: 64 strides of
            # one 4-token page (kv_page_views); keys and values share indices.
            pages_per_unit=self.cache_geometry.unit_elements
            // (block * config.num_key_value_heads * config.head_dim),
        )
        if self.qsa.pages_per_unit != 2 * PAGE_TOKENS // block:
            raise ValueError("Qwen4 KV unit is not keys-then-values of 128 tokens")
        self._qsa_workspace = torch.empty(
            _QSA_WORKSPACE_BYTES, dtype=torch.uint8, device=self.device
        )
        self._qsa_eager = eager_decode_wrapper(self._qsa_workspace)
        # Decode-step QSA attention (every query is one per cache row there): FlashInfer
        # or the split-KV kernels of qsa_decode.py; prompt steps take fused or reference.
        self._qsa_split = qsa_decode_mode() == "split"
        self._qsa_split_rows = qsa_split_max_rows()
        self._qsa_pdl = decode_pdl()
        self._qsa_prefill_fused = qsa_prefill_mode() == "fused"
        _LOG.info(
            "qwen4 QSA decode attention: %s (rows <= %s; PDL %s)",
            "split-KV" if self._qsa_split else "flashinfer",
            "any" if self._qsa_split_rows is None else self._qsa_split_rows,
            "on" if self._qsa_pdl else "off",
        )
        _LOG.warning(
            "qwen4 QSA prefill attention: %s (PDL %s)",
            "fused" if self._qsa_prefill_fused else "reference",
            "on" if self._qsa_pdl else "off",
        )
        _LOG.warning(
            "qwen4 MoE prefill: %s (PDL %s)",
            moe_prefill_mode(),
            "on" if self._qsa_pdl else "off",
        )
        decode_graph_shapes = resolve_decode_graph_shapes(
            cuda_graph_decode_shapes,
            policy=self.cuda_graph_decode,
            width=self.max_seq_len,
            speculative=False,
            max_batch_size=max_batch_size,
        )
        if any(shape[0] > max_batch_size for shape in decode_graph_shapes):
            raise ValueError("Qwen4 CUDA graph batch capacity exceeds max_batch_size")
        if any(shape[1] > self.max_seq_len for shape in decode_graph_shapes):
            raise ValueError("Qwen4 CUDA graph sequence capacity exceeds max_seq_len")
        speculative_shapes = (
            resolve_decode_graph_shapes(
                None,
                policy=self.cuda_graph_decode,
                width=self.max_seq_len,
                speculative=True,
                max_batch_size=speculative_max_batch,
            )
            if drafting and self.cuda_graph_decode != "disabled"
            else ()
        )
        if any(
            shape[1] <= speculative_draft_tokens + 1 + int(drafting)
            for shape in speculative_shapes
        ):
            raise ValueError("Qwen4 CUDA graph sequence capacity is too small to verify")
        self._configure_cuda_graphs(
            {
                "decode": CudaGraphMode(
                    decode_graph_shapes,
                    self._new_decode_graph_step,
                    self._decode_graph_capture_inputs,
                ),
                "speculative": CudaGraphMode(
                    speculative_shapes,
                    self._new_speculative_graph_step,
                    self._speculative_graph_capture_inputs,
                ),
            }
        )
        # The "prefill" mode (CudaRunner._check_cuda_graphs reads it before every prompt
        # step): one graph per (row bucket, decoder layer) of the HC -> MoE -> next-HC span;
        # no shapes when cuda_graph_prefill is "disabled".
        self._prefill_layers = PrefillLayerGraphs(
            self, self._model.language_model, max_tokens=prefill_chunk_size
        )
        _LOG.warning(
            "Qwen4 prompt graphs: %s (%d row buckets x %d layers)",
            cuda_graph_prefill,
            len(self._prefill_layers.buckets),
            self._prefill_layers.layers,
        )
        self._interior_prefill_checkpoints = interior_checkpoint_from_env()
        self._prefill_interior_mask: tuple[bool, ...] | None = None
        self.runner_config = RunnerConfig(
            max_batch_tokens=self.prefill_chunk_size,
            prefill_chunk_size=self.prefill_chunk_size,
            continuation_prefill=True,
            max_accepted_per_step=speculative_draft_tokens + 1,
            cache_layout=self.cache_layout,
            interior_prefill_checkpoints=self._interior_prefill_checkpoints,
        )
        # Read-back of what this runner serves (the engine log keeps it).
        from resin.backend.cuda import verification

        verify_rule = verification.rule() if drafting else "none"
        verify_triton = (
            verification.triton_enabled()
            if drafting and verify_rule == verification.REJECTION
            else False
        )
        _LOG.warning(
            "Qwen4 runner: draft_tokens=%d (drafter: %s, verify: %s, triton_verify: %s), "
            "drafting decode batches <= %s, interior_prefill_checkpoints=%s, speculative graph shapes %s",
            speculative_draft_tokens,
            "checkpoint MTP head" if drafting else "none",
            verify_rule,
            verify_triton,
            speculative_max_batch,
            self._interior_prefill_checkpoints,
            speculative_shapes,
        )

    def _warm_qsa_kernels(self) -> None:
        """Pre-compile QSA split/merge/score Triton kernels outside live serving traffic."""
        from resin_models_cuda.qwen4.qsa_decode import qsa_decode
        from resin_models_cuda.qwen4.qsa_scores import block_scores

        device = self.device
        qsa = self.qsa
        shifts = (0, 1) if self.speculative_draft_tokens else (0,)
        with torch.inference_mode():
            index_query = torch.zeros(
                (1, self.config.indexer_n_heads, qsa.index_dim),
                dtype=torch.bfloat16,
                device=device,
            )
            page_rows = torch.zeros((1, 1), dtype=torch.long, device=device)
            positions_1 = torch.zeros((1,), dtype=torch.long, device=device)
            norm_weight = torch.zeros((qsa.index_dim,), dtype=torch.bfloat16, device=device)
            cos = torch.zeros((1, self.config.rotary_dim), dtype=torch.bfloat16, device=device)
            sin = torch.zeros_like(cos)
            warmup_topk_radix(device)
            for shift in shifts:
                for fill_invalid, pdl_flag in ((True, False), (False, self._qsa_pdl), (False, False)):
                    block_scores(
                        self._cache.index_rows,
                        page_rows,
                        0,
                        index_query,
                        positions_1,
                        norm_weight,
                        self.config.rms_norm_eps,
                        cos,
                        sin,
                        qsa.block,
                        shift=shift,
                        fill_invalid=fill_invalid,
                        pdl=pdl_flag,
                        align_stride=4 if not fill_invalid else 1,
                    )
            if self._qsa_split or self.speculative_draft_tokens:
                q1 = torch.zeros((1, qsa.num_heads, qsa.head_dim), dtype=torch.bfloat16, device=device)
                q3 = torch.zeros((3, qsa.num_heads, qsa.head_dim), dtype=torch.bfloat16, device=device)
                u1 = torch.zeros((1, 1), dtype=torch.long, device=device)
                u3 = torch.zeros((3, 1), dtype=torch.long, device=device)
                sel1 = torch.zeros((1, 1), dtype=torch.long, device=device)
                sel3 = torch.zeros((3, 1), dtype=torch.long, device=device)
                sel1_i32 = torch.zeros((1, 1), dtype=torch.int32, device=device)
                sel3_i32 = torch.zeros((3, 1), dtype=torch.int32, device=device)
                pos3 = torch.zeros((3,), dtype=torch.long, device=device)
                for shift in shifts:
                    if shift == 0 and not self._qsa_split:
                        continue
                    keys = self._cache.keys if shift == 0 else self._cache.mtp_keys
                    values = self._cache.values if shift == 0 else self._cache.mtp_values
                    assert keys is not None and values is not None
                    if shift == 1:
                        qsa_decode(
                            q1,
                            q1,
                            keys,
                            values,
                            u1,
                            0,
                            sel1_i32,
                            positions_1,
                            scale=qsa.softmax_scale,
                            block=qsa.block,
                            pdl=False,
                            shift=1,
                        )
                        for sel_s1 in (sel3, sel3_i32):
                            for splits in (1, 2, 4, 8, 16, 32, 64, 128):
                                qsa_decode(
                                    q3,
                                    q3,
                                    keys,
                                    values,
                                    u1,
                                    0,
                                    sel_s1,
                                    pos3,
                                    scale=qsa.softmax_scale,
                                    block=qsa.block,
                                    pdl=False,
                                    shift=1,
                                    force_splits=splits,
                                )
                    for sel_1, sel_3 in ((sel1, sel3), (sel1_i32, sel3_i32)):
                        qsa_decode(
                            q1,
                            q1,
                            keys,
                            values,
                            u1,
                            0,
                            sel_1,
                            positions_1,
                            scale=qsa.softmax_scale,
                            block=qsa.block,
                            pdl=self._qsa_pdl,
                            shift=shift,
                        )
                        for splits in (1, 2, 4, 8, 16, 32, 64, 128):
                            qsa_decode(
                                q3,
                                q3,
                                keys,
                                values,
                                u3,
                                0,
                                sel_3,
                                pos3,
                                scale=qsa.softmax_scale,
                                block=qsa.block,
                                pdl=self._qsa_pdl,
                                shift=shift,
                                force_splits=splits,
                            )
            if self._qsa_prefill_fused:
                warmup_qsa_prefill(
                    device,
                    heads=qsa.num_heads,
                    kv_heads=qsa.num_kv_heads,
                    dim=qsa.head_dim,
                    idx_heads=self.config.indexer_n_heads,
                    idx_dim=qsa.index_dim,
                    rotary=self.config.rotary_dim,
                    block=qsa.block,
                    top_blocks=qsa.top_blocks,
                    scale=qsa.softmax_scale,
                    pdl=self._qsa_pdl,
                    include_shift=bool(self.speculative_draft_tokens),
                )
            warmup_conv_prefill(
                device,
                conv_dim=self.config.linear_conv_dim,
                key_dim=self.config.linear_key_dim,
                val_dim=self.config.linear_value_dim,
                num_value_heads=self.config.linear_num_value_heads,
                ple_width=self.config.hc_hidden_size,
                pdl=self._qsa_pdl,
            )
            if moe_prefill_mode() == "fused":
                warmup_moe_prefill(device)
            # Warm 3D-gate gated_rms_norm and fused QSA norm+RoPE+KV store (packed & unpacked).
            from resin_models_cuda.qwen4.norms import fused_qkv_idx_norm_rope_kv_store, gated_rms_norm

            g3_x = torch.zeros((self.config.linear_num_value_heads, self.config.linear_value_head_dim), dtype=torch.bfloat16, device=device)
            g3_g = torch.zeros((1, self.config.linear_num_value_heads, self.config.linear_value_head_dim), dtype=torch.bfloat16, device=device)
            for w_dtype in (torch.bfloat16, torch.float32):
                g3_w = torch.ones((self.config.linear_value_head_dim,), dtype=w_dtype, device=device)
                gated_rms_norm(g3_x, g3_g, g3_w, self.config.rms_norm_eps)
            warm_cache = self._cache.graph_cache(1, PAGE_TOKENS)
            for grp in warm_cache.groups:
                grp.slab_ids.zero_()
                grp.slotnums.zero_()
                grp.first_blocks.zero_()
            warm_packed = packed_cache(warm_cache, torch.zeros((1,), dtype=torch.long, device=device))
            qkv_w = (
                qsa.num_heads * 2 * qsa.head_dim
                + 2 * qsa.num_kv_heads * qsa.head_dim
                + (self.config.indexer_n_heads + 1) * qsa.index_dim
            )
            dummy_fused = torch.zeros((1, 1, qkv_w), dtype=torch.bfloat16, device=device)
            dummy_qw = torch.zeros((qsa.head_dim,), dtype=torch.bfloat16, device=device)
            dummy_iqw = torch.zeros((qsa.index_dim,), dtype=torch.bfloat16, device=device)
            dummy_cos = torch.ones((1, 1, self.config.rotary_dim), dtype=torch.bfloat16, device=device)
            dummy_pos = torch.zeros((1, 1), dtype=torch.long, device=device)
            for shift in shifts:
                cg = TARGET_GROUP if shift == 0 else MTP_GROUP
                for wc in (warm_cache, warm_packed):
                    fused_qkv_idx_norm_rope_kv_store(
                        dummy_fused,
                        dummy_qw,
                        dummy_qw,
                        dummy_iqw,
                        self.config.rms_norm_eps,
                        dummy_cos,
                        dummy_cos,
                        dummy_pos,
                        wc,
                        cache_group=cg,
                        cache_layer=0,
                        storage_shift=shift,
                        heads=qsa.num_heads,
                        kv_heads=qsa.num_kv_heads,
                        head_dim=qsa.head_dim,
                        idx_heads=self.config.indexer_n_heads,
                        idx_dim=qsa.index_dim,
                        pdl=self._qsa_pdl,
                    )
            self._cache.reset_null()
            # Warm CPU-offloaded PLE UVA gather kernel outside live serving traffic.
            dummy_tok = torch.zeros((1, 1), dtype=torch.long, device=device)
            for layer_id in self.config.ple_layers:
                emb = self._model.language_model.layers[layer_id].ple.ple_embedding
                if emb.is_cpu_offloaded:
                    emb.lookup(dummy_tok, dummy_tok, dummy_tok)
            torch.cuda.empty_cache()

    def capture_cuda_graphs(self):
        """Capture every mode, then measure the device memory the captures took against the
        activation reserve the KV pool was planned around (an error past it). Read back in the
        engine log: the prompt graphs' largest bucket sets the size of the region captures."""
        stats = super().capture_cuda_graphs()
        self._warm_qsa_kernels()
        torch.cuda.synchronize(self.device)
        torch.cuda.empty_cache()
        free_after, _ = torch.cuda.mem_get_info(self.device)
        used = activation_reserve_use(
            self._free_at_plan, free_after, self._planned_bytes, self._activation_reserve_bytes
        )
        _LOG.warning(
            "Qwen4 graph capture memory: %.2f GiB of the %.2f GiB activation reserve "
            "(prompt graphs up to %d rows; torch peak reserved %.2f GiB)",
            used / 1024**3,
            self._activation_reserve_bytes / 1024**3,
            max(self._prefill_layers.buckets, default=0),
            torch.cuda.max_memory_reserved(self.device) / 1024**3,
        )
        return stats

    # ------------------------------------------------------------------ helpers
    def _block_rotary(self, num_blocks: int) -> tuple[torch.Tensor, torch.Tensor]:
        if hasattr(self, "_block_cos") and num_blocks <= self._block_cos.shape[0]:
            return self._block_cos[:num_blocks], self._block_sin[:num_blocks]
        starts = torch.arange(num_blocks, device=self.device) * self.qsa.block
        return self._model.language_model.rotary(starts, torch.bfloat16)

    def _uses_qsa_split(self, queries: int, *, shift: int = 0) -> bool:
        if shift != 0:
            return True
        return self._qsa_split and (self._qsa_split_rows is None or queries <= self._qsa_split_rows)

    def _sparse(
        self,
        cache,
        positions,
        num_blocks,
        *,
        graph=None,
        rotary=None,
        queries_per_row=None,
        group: int = TARGET_GROUP,
        shift: int = 0,
    ):
        use_flashinfer = not self._uses_qsa_split(positions.numel(), shift=shift)
        run = QsaSparseRun(
            cache,
            self.qsa,
            positions,
            num_blocks,
            eager_wrapper=self._qsa_eager if (use_flashinfer and graph is None) else None,
            graph=graph if use_flashinfer else None,
            queries_per_row=queries_per_row,
            group=group,
            shift=shift,
        )
        return _Attention(
            sparse=run,
            rotary=self._block_rotary(num_blocks) if rotary is None else rotary,
            split=self._qsa_split,
            split_rows=self._qsa_split_rows,
            pdl=self._qsa_pdl,
        )

    def _draft_forward(self, cache, token_ids, multi, positions, attention):
        """The MTP head on [B, T] next tokens and multi streams at ``positions``."""
        language = self._model.language_model
        embeddings = language.embed_tokens(token_ids)
        cos, sin = language.rotary(positions, embeddings.dtype)
        return self._model.mtp(embeddings, multi, positions, cos, sin, cache, attention)

    def _initial_state(self, cache: Qwen4DeviceCache, contexts: torch.Tensor):
        """Each row's saved states before its chunk ([N] contexts); fresh rows
        (context 0) start from zeros and an EOS n-gram context."""
        index = cache.state_slots((contexts - 1).clamp_min(0))
        fresh = contexts == 0
        recurrent = cache.recurrent_states[index]
        convolution = cache.convolution_states[index]
        ngram = cache.ngram_context[index]
        ple = cache.ple_conv_states[index][:, 0]
        recurrent.masked_fill_(fresh[:, None, None, None, None], 0)
        convolution.masked_fill_(fresh[:, None, None, None], 0)
        ngram.masked_fill_(fresh[:, None], self.config.eos_token_id)
        ple.masked_fill_(fresh[:, None, None], 0)
        return recurrent, convolution, (ngram, ple)

    def _store_state(self, cache, positions, recurrent, convolution, ple) -> None:
        index = cache.state_slots(positions)
        cache.recurrent_states[index] = recurrent
        cache.convolution_states[index] = convolution
        context, conv_state = ple
        cache.ngram_context[index] = context
        cache.ple_conv_states[index] = conv_state[:, None]

    def _qsa_part(
        self, cache, positions, host_positions, last, *, group: int = TARGET_GROUP, shift: int = 0
    ) -> QsaPromptPart:
        num_blocks = max(1, (last + 1) // self.qsa.block)
        need_eager = shift == 0 and not self._qsa_prefill_fused
        run = QsaSparseRun(
            cache,
            self.qsa,
            positions,
            num_blocks,
            eager_wrapper=self._qsa_eager if need_eager else None,
            group=group,
            shift=shift,
        )
        return QsaPromptPart(run, tuple(host_positions), self._block_rotary(num_blocks))

    def _packed_attention(
        self,
        cache,
        packing: PackedRows,
        contexts,
        positions,
        *,
        group: int = TARGET_GROUP,
        shift: int = 0,
    ):
        """Each row's head (queries that keep every block, position <= dense limit)
        joins one ragged dense causal prefill; every later query joins one QSA run
        planned once for the forward (rows whose tail is one query share a
        decode-style selector, longer tails select per row)."""
        dense_limit = self.qsa.dense_limit()
        dense, dense_lengths, single, multi = [], [], [], []
        for row, (start, end) in enumerate(zip(packing.starts, packing.ends, strict=True)):
            head = dense_head_length(contexts[row], end - start, dense_limit)
            if head:
                dense.append(row)
                dense_lengths.append(head)
            if end - start - head == 1:
                single.append(row)
            elif end - start > head:
                multi.append((row, start + head))
        device = self.device

        def long_tensor(values):
            return torch.tensor(values, dtype=torch.long, device=device)

        prepared = dense_tokens = dense_slice = None
        if dense:
            lengths = tuple(dense_lengths)
            dense_cache = (
                cache if len(dense) == packing.count else select_rows(cache, long_tensor(dense))
            )
            if group == MTP_GROUP:
                dense_cache = dense_cache.mtp_view()
                layer_count = 1
            else:
                layer_count = self.cache_geometry.block_units
            prepared = self._attention.prepare(
                dense_cache,
                group_index=group,
                layer_count=layer_count,
                sequence_lengths=long_tensor(
                    [
                        contexts[row] + length + shift
                        for row, length in zip(dense, lengths, strict=True)
                    ]
                ),
                tokens=sum(lengths),
                softmax_scale=self.softmax_scale,
                query_lengths=lengths,
            )
            if sum(lengths) != packing.tokens:
                dense_token_list = [
                    token
                    for row, length in zip(dense, lengths, strict=True)
                    for token in range(packing.starts[row], packing.starts[row] + length)
                ]
                dense_tokens = long_tensor(dense_token_list)
                dense_slice = _contiguous_slice(dense_token_list)
        parts, sparse_tokens = [], []

        def position_of(row, token):
            return contexts[row] + token - packing.starts[row]

        if single:
            tokens = [packing.ends[row] - 1 for row in single]
            host = [position_of(row, token) for row, token in zip(single, tokens, strict=True)]
            parts.append(
                self._qsa_part(
                    select_rows(cache, long_tensor(single)),
                    positions.index_select(0, long_tensor(tokens)),
                    host,
                    max(host),
                    group=group,
                    shift=shift,
                )
            )
            sparse_tokens.extend(tokens)
        for row, first in multi:
            end = packing.ends[row]
            tokens = list(range(first, end))
            host = [position_of(row, token) for token in tokens]
            parts.append(
                self._qsa_part(
                    cache.row(row),
                    positions[first:end],
                    host,
                    host[-1],
                    group=group,
                    shift=shift,
                )
            )
            sparse_tokens.extend(tokens)
        sparse = sparse_slice = None
        if parts:
            sparse_slice = _contiguous_slice(sparse_tokens)
            prompt_run = (
                QsaPromptRun(
                    parts,
                    self.qsa,
                    self._qsa_eager,
                    fused=self._qsa_prefill_fused,
                    pdl=self._qsa_pdl,
                )
                if shift == 0
                else QsaShiftedPromptRun(parts, fused=self._qsa_prefill_fused)
            )
            sparse = (long_tensor(sparse_tokens), prompt_run)
        return _PackedAttention(
            prepared,
            dense_tokens,
            sparse,
            dense_slice=dense_slice,
            sparse_slice=sparse_slice,
        )

    def _plan_interior_checkpoints(
        self, plan, packing: PackedRows, context_list: list[int]
    ) -> tuple[PrefillCheckpointCapture | None, list[tuple[int, int]], tuple[bool, ...] | None]:
        """Inspect STATE_GROUP checkpoint slots for interior prefill boundaries.

        Returns ``(capture, destinations, interior_mask)`` where ``destinations`` holds
        ``(slab, slot)`` aligned with ``capture.plan.rows`` and ``interior_mask`` aligns
        with ``checkpoint_slots`` for ``_copy_state_checkpoints``.
        """
        if not getattr(self, "_interior_prefill_checkpoints", False):
            return None, [], None
        cache_groups = getattr(plan, "cache_groups", None)
        if not cache_groups or len(cache_groups) <= STATE_GROUP:
            return None, [], None
        state_plan = cache_groups[STATE_GROUP].state
        if state_plan is None or not state_plan.checkpoint_slots:
            return None, [], None
        entries: list[tuple[int, int]] = []
        dest_by_row: dict[int, tuple[int, int]] = {}
        mask: list[bool] = []
        for _, row, prefix_length, dst_slab, dst_slot in state_plan.checkpoint_slots:
            row_i = int(row)
            prefix_i = int(prefix_length)
            row_ctx = context_list[row_i]
            row_len = packing.ends[row_i] - packing.starts[row_i]
            end_pos = row_ctx + row_len
            if row_ctx < prefix_i < end_pos:
                if row_i in dest_by_row:
                    raise ValueError(f"multiple interior checkpoints scheduled for row {row_i}")
                entries.append((row_i, prefix_i - row_ctx))
                dest_by_row[row_i] = (int(dst_slab), int(dst_slot))
                mask.append(True)
            else:
                mask.append(False)
        if not entries:
            return None, [], tuple(mask)
        cp_plan = PrefillCheckpoints.from_rows(packing, entries)
        destinations = [dest_by_row[r] for r in cp_plan.rows]
        return PrefillCheckpointCapture.for_plan(cp_plan), destinations, tuple(mask)

    def _store_interior_checkpoints(
        self,
        cache,
        capture: PrefillCheckpointCapture,
        destinations: list[tuple[int, int]],
        *,
        persist_mtp: bool,
    ) -> None:
        if capture.ple is None or capture.multi is None:
            raise RuntimeError("interior prefill checkpoint capture is incomplete")
        if len(capture.recurrent_layers) != len(capture.conv_layers):
            raise RuntimeError("interior prefill checkpoint linear layer count mismatch")
        slabs = torch.tensor([s for s, _ in destinations], dtype=torch.long, device=self.device)
        slots = torch.tensor([s for _, s in destinations], dtype=torch.long, device=self.device)
        dst = (slabs, slots)
        cache.recurrent_states[dst] = torch.stack(capture.recurrent_layers, dim=1)
        cache.convolution_states[dst] = torch.stack(capture.conv_layers, dim=1)
        snap_ngram, snap_ple_conv = capture.ple
        cache.ngram_context[dst] = snap_ngram
        cache.ple_conv_states[dst] = snap_ple_conv[:, None]
        if persist_mtp:
            cache.target_hidden_states[dst] = capture.multi
        else:
            cache.target_hidden_states[dst] = 0

    def _copy_state_checkpoints(
        self,
        storage: torch.Tensor,
        addresses: torch.Tensor,
        *,
        candidates: torch.Tensor | None = None,
        ends: torch.Tensor | None = None,
    ) -> torch.Tensor:
        from resin.backend.cuda.state_triton import copy_state

        interior_mask = self._prefill_interior_mask
        self._prefill_interior_mask = None
        if interior_mask is None or not any(interior_mask):
            return copy_state(storage, addresses, candidates=candidates, ends=ends)
        if len(interior_mask) != len(addresses):
            raise RuntimeError(
                f"interior checkpoint mask length {len(interior_mask)} != slots {len(addresses)}"
            )
        if all(interior_mask):
            return torch.ones(len(addresses), dtype=torch.bool, device=storage.device)
        endpoint_indices = [i for i, is_interior in enumerate(interior_mask) if not is_interior]
        idx = torch.tensor(endpoint_indices, dtype=torch.long, device=storage.device)
        endpoint_flags = copy_state(
            storage,
            addresses.index_select(0, idx),
            candidates=None if candidates is None else candidates.index_select(0, idx),
            ends=ends,
        )
        flags = torch.ones(len(addresses), dtype=torch.bool, device=storage.device)
        flags.index_copy_(0, idx, endpoint_flags)
        return flags

    # ------------------------------------------------------------------ eager
    def _prefill(self, plan, rows, cache, token_ids, positions) -> ForwardOutput:
        """Every prompt row in one forward over the packed ``[1, T]`` tokens."""
        packing = PackedRows(rows, self.device)
        context_list = [int(context) for context in plan.context_lengths]
        if len(context_list) != packing.count:
            raise ValueError("Qwen4 prefill plan's context lengths disagree with its rows")
        contexts = torch.tensor(context_list, dtype=torch.long, device=self.device)
        recurrent, convolution, ple = self._initial_state(cache, contexts)
        persist_mtp = bool(self.speculative_draft_tokens)
        # Each row's target stream before its chunk (the drafter's first pair);
        # read before this forward stores the rows' new states.
        previous_multi = (
            cache.target_hidden_states[cache.state_slots((contexts - 1).clamp_min(0))]
            if persist_mtp
            else None
        )
        attention = self._packed_attention(cache, packing, context_list, positions)
        language = self._model.language_model
        capture, interior_dests, interior_mask = self._plan_interior_checkpoints(
            plan, packing, context_list
        )
        self._prefill_interior_mask = interior_mask
        lang_kwargs: dict[str, object] = {}
        if capture is not None:
            lang_kwargs["checkpoint_capture"] = capture
        hidden, recurrent, convolution, ple, multi = language(
            token_ids[None],
            positions[None],
            cache=packed_cache(cache, packing.token_rows),
            attention=attention,
            recurrent_states=recurrent,
            convolution_states=convolution,
            ple_states=ple,
            packing=packing,
            # The layer regions (graphs or eager) exist on the fused HC prompt path only.
            prefill_region=self._prefill_layers.run if language.hc_prefill == "fused" else None,
            **lang_kwargs,
        )
        logits = self._model.logits(hidden[0].index_select(0, packing.last_tokens))
        scores = (
            prompt_scores(plan, hidden[0], self._model.logits)
            if plan.needs_prompt_logprobs
            else None
        )
        last_positions = positions.index_select(0, packing.last_tokens)
        if persist_mtp:
            assert multi is not None
            cache.target_hidden_states[cache.state_slots(last_positions)] = multi[0].index_select(
                0, packing.last_tokens
            )
        self._store_state(cache, last_positions, recurrent, convolution, ple)
        sampled = self._sample(logits, plan)
        # The first token reaches the host before the drafter's prompt pass is
        # enqueued, so that pass stays off the time to first token.
        output = format_output(logits, sampled, plan, prompt_logprobs=scores)
        if capture is not None:
            self._store_interior_checkpoints(
                cache, capture, interior_dests, persist_mtp=persist_mtp
            )
        if persist_mtp:
            assert multi is not None and previous_multi is not None
            self._prefill_draft(
                cache, packing, context_list, token_ids, multi[0], previous_multi
            )
            for sequence in plan.sequence_ids:
                self._draft_hidden.pop(int(sequence), None)
        return output

    def _may_draft(self, plan) -> bool:
        """Whether this decode step drafts: at most ``speculative_max_batch`` rows.

        Every prompt and ordinary decode step maintains ``MTP_GROUP`` KV and
        ``target_hidden_states``, so rows arriving on a prefix-cache hit or
        returning from a larger batch draft cleanly once the decode batch fits
        ``speculative_max_batch``. Ordinary decode steps drop cached seeds so the
        next drafting step reseeds from ``target_hidden_states``."""
        if not self.speculative_draft_tokens:
            return False
        assert self.speculative_max_batch is not None
        if plan.num_sequences <= self.speculative_max_batch:
            return True
        for sequence in plan.sequence_ids:
            self._draft_hidden.pop(int(sequence), None)
        return False

    def _prefill_draft(
        self, cache, packing, contexts, token_ids, multi, previous_multi
    ) -> None:
        """Write the MTP drafter's shifted KV over every packed prompt row.

        The pass at logical position p pairs the target's multi stream at p with
        token p + 1 and writes ``MTP_GROUP`` physical slot p + 1 (always inside
        the row's writable prefill lease ``context .. context + len - 1``, never
        touching shared read-only prefix pages ``< context``). The anchor pass at
        ``end - 1`` runs on the first decode step (``_initialize_drafts``) at
        physical slot ``end`` inside the decode lease."""
        draft = draft_prefill_plan(packing.starts, packing.ends, contexts)
        if not draft.rows:
            return
        device = self.device

        def long_tensor(values):
            return torch.tensor(values, dtype=torch.long, device=device)

        ids = token_ids.index_select(0, long_tensor(draft.ids))
        streams = torch.cat((previous_multi, multi)).index_select(0, long_tensor(draft.streams))
        draft_positions = long_tensor(draft.positions)
        draft_packing = PackedRows(draft.spans, device)
        draft_cache = (
            cache
            if len(draft.rows) == packing.count
            else select_rows(cache, long_tensor(draft.rows))
        )
        attention = self._packed_attention(
            draft_cache,
            draft_packing,
            list(draft.firsts),
            draft_positions,
            group=MTP_GROUP,
            shift=1,
        )
        self._draft_forward(
            packed_cache(draft_cache, draft_packing.token_rows),
            ids[None],
            streams[None],
            draft_positions[None],
            attention,
        )

    def _decode_hidden(self, cache, token_ids, positions, attention):
        previous = (positions - 1).clamp_min(0)
        hidden, _, _, _, _ = self._model.language_model(
            token_ids[:, None],
            positions[:, None],
            cache=cache,
            attention=attention,
            recurrent_pool=cache.recurrent_pool(previous, positions),
        )
        return hidden[:, -1]

    def _ordinary_decode(self, plan, cache, anchors, positions) -> ForwardOutput:
        previous = (positions - 1).clamp_min(0)
        previous_multi = (
            cache.target_hidden_states[cache.state_slots(previous)]
            if self.speculative_draft_tokens
            else None
        )
        num_blocks = max(1, (int(positions.max()) + 1) // self.qsa.block)
        attention = self._sparse(cache, positions, num_blocks)
        logits = self._model.logits(self._decode_hidden(cache, anchors, positions, attention))
        if previous_multi is not None:
            mtp_blocks = max(1, (int(previous.max()) + 1) // self.qsa.block)
            mtp_attention = self._sparse(
                cache, previous, mtp_blocks, group=MTP_GROUP, shift=1
            )
            self._draft_forward(
                cache, anchors[:, None], previous_multi[:, None], previous[:, None], mtp_attention
            )
        return format_output(logits, self._sample(logits, plan), plan)

    def _eager_forward(self, plan, rows, cache, token_ids, positions):
        self._prefill_interior_mask = None
        if plan.phase == BatchPhase.PREFILL:
            with self._prefill_graphs():
                return self._prefill(plan, rows, cache, token_ids, positions)
        if self._may_draft(plan):
            return self._speculative_decode(plan, cache, token_ids, positions)
        return self._ordinary_decode(plan, cache, token_ids, positions)

    # ------------------------------------------------------------ speculation
    @torch.inference_mode()
    def _initialize_drafts(self, plan, cache, anchors, positions):
        """Seed drafting sequences that have none: the MTP head on (anchor, target
        multi stream at P - 1) at logical P - 1 (physical P inside the decode lease)."""
        sequence_ids = tuple(map(int, plan.sequence_ids))
        missing = [row for row, sequence in enumerate(sequence_ids) if sequence not in self._draft_hidden]
        if not missing:
            return
        if len(missing) == len(sequence_ids):
            sub_cache, sub_anchors, sub_positions = cache, anchors, positions
        else:
            index = torch.tensor(missing, dtype=torch.long, device=self.device)
            sub_cache = select_rows(cache, index)
            sub_anchors = anchors.index_select(0, index)
            sub_positions = positions.index_select(0, index)
        previous = (sub_positions - 1).clamp_min(0)
        multi = sub_cache.target_hidden_states[sub_cache.state_slots(previous)]
        attention = self._sparse(
            sub_cache,
            previous,
            max(1, (int(previous.max()) + 1) // self.qsa.block),
            group=MTP_GROUP,
            shift=1,
        )
        hidden, multi = self._draft_forward(
            sub_cache, sub_anchors[:, None], multi[:, None], previous[:, None], attention
        )
        seed = torch.cat((hidden[:, 0], multi[:, 0]), dim=-1)
        for slot, row in enumerate(missing):
            self._draft_hidden[sequence_ids[row]] = seed[slot].clone()

    def _persistent_draft_hidden(self, sequence_ids, capacity):
        seed = torch.zeros(
            (capacity, self._seed_width), dtype=torch.bfloat16, device=self.device
        )
        for row, sequence in enumerate(sequence_ids):
            stored = self._draft_hidden.get(sequence)
            if stored is None:
                raise RuntimeError(f"sequence {sequence} has no drafter seed")
            seed[row].copy_(stored)
        return seed

    def _commit_draft_state(self, cache, pool, positions, multi, windows, ple, accepted):
        """Store the state after each row's last accepted token at its position."""
        from resin_models_cuda.qwen3_5.gdn_decode import gdn_commit

        config, geometry = self.config, self.cache_geometry
        committed = positions + accepted
        slots = cache.state_slots(committed)
        use_fused_commit = (
            pool.states.is_cuda
            and getattr(pool, "convolution_states", None) is not None
            and isinstance(slots, tuple)
        )
        if use_fused_commit:
            from resin_models_cuda.qwen4.gdn_fused import fused_decode_enabled, gdn_fused_commit

            use_fused_commit = fused_decode_enabled()
        if use_fused_commit:
            slabs, slot_ids = slots
            state_stride = cache.recurrent_states.stride()
            conv_stride = cache.convolution_states.stride()
            committed_state = slabs * state_stride[0] + slot_ids * state_stride[1]
            committed_conv = slabs * conv_stride[0] + slot_ids * conv_stride[1]
            gdn_fused_commit(
                pool,
                config.linear_layer_count,
                pool.destination,
                committed_state,
                committed_conv,
                windows,
                accepted,
                num_value_heads=config.linear_num_value_heads,
                key_dim=config.linear_key_head_dim,
                value_dim=config.linear_value_head_dim,
            )
        else:
            gdn_commit(
                pool,
                config.linear_layer_count,
                pool.destination,
                cache.state_offsets(committed),
                accepted,
                num_value_heads=config.linear_num_value_heads,
                key_dim=config.linear_key_head_dim,
                value_dim=config.linear_value_head_dim,
            )
            cache.convolution_states[slots] = state_after(
                windows, accepted, geometry.conv_state_length
            )
        history, ple_window = ple
        cache.ngram_context[slots] = state_after(history, accepted, geometry.ngram_context)
        cache.ple_conv_states[slots] = state_after(
            ple_window, accepted, geometry.ple_state_length
        )[:, None]
        cache.target_hidden_states[slots] = multi.gather(
            1, accepted[:, None, None].expand(-1, 1, multi.shape[-1])
        ).squeeze(1)

    def _draft_step(
        self, cache, anchors, positions, seed, sample, attention, *, verify=None
    ) -> _DraftStep:
        """Draft k tokens, verify them with the target, commit, reseed.

        ``attention(kind, query_positions)`` gives the QSA run for one query per row
        (kind "draft") or the verify block's k + 1 queries per row ("verify").
        Draft j and the target's column j sample at the same offset (step j).
        When ``verify`` is provided (RESIN_SPEC_VERIFY=rejection), draft logits are
        retained and verified by lossless rejection sampling; otherwise exact match."""
        k = self.speculative_draft_tokens
        hidden, multi = seed[:, : self.config.hidden_size], seed[:, self.config.hidden_size :]
        columns = []
        draft_logits_list = [] if verify is not None else None
        for step in range(k):
            if step:
                draft_positions = positions + step - 1
                hidden, multi = self._draft_forward(
                    cache,
                    columns[-1][:, None],
                    multi[:, None],
                    draft_positions[:, None],
                    attention("draft", draft_positions),
                )
                hidden, multi = hidden[:, 0], multi[:, 0]
            step_logits = self._model.logits(hidden)
            if draft_logits_list is not None:
                draft_logits_list.append(step_logits)
            columns.append(sample(step_logits, step))
        drafts = torch.stack(columns, dim=1)
        verify_ids = torch.cat((anchors[:, None], drafts), dim=1)
        verify_positions = positions[:, None] + self._verify_offsets
        previous = (positions - 1).clamp_min(0)
        assert self._pending is not None
        pool = replace(
            cache.recurrent_pool(previous, positions), pending=self._pending[:, : len(positions)]
        )
        verify_attention = attention("verify", verify_positions.reshape(-1))
        target_hidden, target_multi, windows, ple = self._model.language_model.verify(
            verify_ids, verify_positions, cache, verify_attention, pool
        )
        logits = self._model.logits(target_hidden)
        targets = sample(logits, 0)
        if verify is not None:
            assert draft_logits_list is not None
            draft_logits = torch.stack(draft_logits_list, dim=1)
            acceptance = verify(drafts, draft_logits, targets, logits, positions)
        else:
            acceptance = DeviceAcceptance.from_samples(drafts, targets, positions)
        accepted = acceptance.accepted_drafts
        self._commit_draft_state(cache, pool, positions, target_multi, windows, ple, accepted)
        # Rewrite the drafter's shifted KV over the block from the target's streams;
        # the output at the last accepted token seeds the next step. Columns past it
        # are rewritten by a later step before anything reads them.
        repair_attention = attention("repair", verify_positions.reshape(-1))
        repaired, repaired_multi = self._draft_forward(
            cache, acceptance.tokens, target_multi, verify_positions, repair_attention
        )
        index = accepted[:, None, None]
        next_seed = torch.cat(
            (
                repaired.gather(1, index.expand(-1, 1, repaired.shape[-1])).squeeze(1),
                repaired_multi.gather(1, index.expand(-1, 1, repaired_multi.shape[-1])).squeeze(1),
            ),
            dim=-1,
        )
        return _DraftStep(drafts, targets, logits, acceptance, next_seed)

    def _speculative_decode(self, plan, cache, anchors, positions) -> ForwardOutput:
        from resin.backend.cuda import verification

        k = self.speculative_draft_tokens
        sequence_ids = tuple(map(int, plan.sequence_ids))
        self._initialize_drafts(plan, cache, anchors, positions)
        seed = self._persistent_draft_hidden(sequence_ids, len(sequence_ids))
        num_blocks = max(1, (int(positions.max()) + k + 1) // self.qsa.block)
        rotary = self._block_rotary(num_blocks)

        def attention(kind, query_positions):
            if kind == "verify":
                return self._sparse(
                    cache,
                    query_positions,
                    num_blocks,
                    rotary=rotary,
                    queries_per_row=k + 1,
                )
            return self._sparse(
                cache,
                query_positions,
                num_blocks,
                rotary=rotary,
                queries_per_row=k + 1 if kind == "repair" else None,
                group=MTP_GROUP,
                shift=1,
            )

        verify_fn = None
        if verification.rule() == verification.REJECTION:
            sampling = self._sampler.tensors(plan, self.vocab_size, self.device)
            verify_fn = lambda d, dl, t, tl, p: verification.verify(d, dl, t, tl, p, sampling)

        result = self._draft_step(
            cache,
            anchors,
            positions,
            seed,
            lambda logits, step: self._sample(logits, plan, step),
            attention,
            verify=verify_fn,
        )
        acceptance = result.acceptance
        return _Completion(
            self,
            sequence_ids,
            None,
            acceptance.tokens,
            acceptance.counts,
            acceptance.feedback(),
            rows=plan.num_sequences,
            stats=self._speculation,
            device=self.device,
            plan=plan,
            scores=score_completion(result.logits, acceptance, plan),
            next_hidden=result.next_seed,
        ).result()

    # ------------------------------------------------------------------ graphs
    def _decode_graph_capture_inputs(self, shape: GraphShape) -> dict[str, object]:
        batch_size, _ = shape
        inputs: dict[str, object] = {
            "token_ids": (0,) * batch_size,
            "positions": (1,) * batch_size,
            **capture_sampling_inputs(batch_size, self.vocab_size, unique_seeds=True),
        }
        inputs.update(self._cache.graph_shape_capture_inputs(*shape))
        return inputs

    def _speculative_graph_capture_inputs(self, shape: GraphShape) -> dict[str, object]:
        inputs = self._decode_graph_capture_inputs(shape)
        inputs["draft_hidden"] = torch.zeros(
            (shape[0], self._seed_width), dtype=torch.bfloat16, device=self.device
        )
        return inputs

    def _graph_attention_for(self, shape: GraphShape, queries: int | None = None):
        """QSA graph buffers of ``shape`` for ``queries`` queries (default one per row);
        each query count has its own planned wrapper and workspace when FlashInfer
        handles it (None when split-KV QSA handles that query count)."""
        queries = shape[0] if queries is None else queries
        cache = self._graph_device_caches.get(shape)
        if cache is None:
            cache = self._cache.graph_cache(*shape)
            self._graph_device_caches[shape] = cache
        num_blocks = shape[1] // self.qsa.block
        if shape not in self._graph_rotary:
            self._graph_rotary[shape] = self._block_rotary(num_blocks)
        if self._uses_qsa_split(queries):
            return None
        buffers = self._graph_attention.get((shape, queries))
        if buffers is None:
            workspace = torch.empty(_QSA_WORKSPACE_BYTES, dtype=torch.uint8, device=self.device)
            buffers = graph_buffers(queries, num_blocks, self.qsa, workspace)
            self._graph_attention[(shape, queries)] = buffers
        return buffers

    def _new_speculative_graph_step(self, shape: GraphShape) -> CudaGraphStep:
        """One CUDA graph for a whole drafting step (see ``_draft_step``)."""
        batch_size, width = shape
        k = self.speculative_draft_tokens
        verify_buffers = self._graph_attention_for(shape, batch_size * (k + 1))
        cache = self._graph_device_caches[shape]
        rotary = self._graph_rotary[shape]
        num_blocks = width // self.qsa.block
        token_ids = torch.empty(batch_size, dtype=torch.long, device=self.device)
        positions = torch.empty(batch_size, dtype=torch.long, device=self.device)
        seed = torch.empty(
            (batch_size, self._seed_width), dtype=torch.bfloat16, device=self.device
        )
        sampling = self._sampler.empty(batch_size, self.device)
        output_ids = torch.empty((batch_size, 2 * k + 1), dtype=torch.long, device=self.device)

        def attention(kind, query_positions):
            if kind == "verify":
                return self._sparse(
                    cache, query_positions, num_blocks,
                    graph=verify_buffers, rotary=rotary, queries_per_row=k + 1,
                )
            return self._sparse(
                cache,
                query_positions,
                num_blocks,
                rotary=rotary,
                queries_per_row=k + 1 if kind == "repair" else None,
                group=MTP_GROUP,
                shift=1,
            )

        def sample(logits, step):
            if logits.ndim == 3:
                return self._sampler.sample_block(logits, sampling, start_step=step)
            return graph_sample(self._sampler, logits, sampling, step)

        from resin.backend.cuda import verification

        verify_fn = (
            (lambda d, dl, t, tl, p: verification.verify(d, dl, t, tl, p, sampling))
            if verification.rule() == verification.REJECTION
            else None
        )

        def launch() -> None:
            result = self._draft_step(
                cache, token_ids, positions, seed, sample, attention, verify=verify_fn
            )
            self._spec_logits[shape] = result.logits
            self._spec_acceptance[shape] = result.acceptance
            self._spec_next_seed[shape] = result.next_seed
            output_ids[:, :k].copy_(result.drafts)
            output_ids[:, k:].copy_(result.acceptance.tokens)

        inputs = {"token_ids": token_ids, "positions": positions, "draft_hidden": seed}
        inputs.update(self._cache.graph_device_inputs(cache))
        inputs.update(self._sampler.graph_inputs(sampling))
        self._spec_feedback_inputs[shape] = inputs
        return CudaGraphStep(
            inputs=inputs,
            output=output_ids,
            launch=launch,
            phase_timing=None,
            prepare=self._cache.reset_null,
        )

    def _new_decode_graph_step(self, shape: GraphShape) -> CudaGraphStep:
        batch_size, width = shape
        buffers = self._graph_attention_for(shape)
        cache = self._graph_device_caches[shape]
        rotary = self._graph_rotary[shape]
        num_blocks = width // self.qsa.block
        token_ids = torch.empty(batch_size, dtype=torch.long, device=self.device)
        positions = torch.empty(batch_size, dtype=torch.long, device=self.device)
        sampling = self._sampler.empty(batch_size, self.device)
        output_ids = torch.empty((batch_size, 1), dtype=torch.long, device=self.device)

        def launch() -> None:
            previous = (positions - 1).clamp_min(0)
            previous_multi = (
                cache.target_hidden_states[cache.state_slots(previous)]
                if self.speculative_draft_tokens
                else None
            )
            attention = self._sparse(
                cache, positions, num_blocks, graph=buffers, rotary=rotary
            )
            logits = self._model.logits(
                self._decode_hidden(cache, token_ids, positions, attention)
            )
            if previous_multi is not None:
                mtp_attention = self._sparse(
                    cache, previous, num_blocks, rotary=rotary, group=MTP_GROUP, shift=1
                )
                self._draft_forward(
                    cache,
                    token_ids[:, None],
                    previous_multi[:, None],
                    previous[:, None],
                    mtp_attention,
                )
            self._graph_logits[shape] = logits
            output_ids[:, 0].copy_(graph_sample(self._sampler, logits, sampling, 0))
            self._graph_acceptance[shape] = DeviceAcceptance.from_samples(
                output_ids[:, :0], output_ids, positions
            )

        inputs = {"token_ids": token_ids, "positions": positions}
        inputs.update(self._cache.graph_device_inputs(cache))
        inputs.update(self._sampler.graph_inputs(sampling))
        self._feedback_graph_inputs[shape] = inputs
        return CudaGraphStep(
            inputs=inputs,
            output=output_ids,
            launch=launch,
            phase_timing=None,
            prepare=self._cache.reset_null,
        )

    def _graph_forward(self, plan, cache_plan, *, enqueue=False, feedback=None):
        self._prefill_interior_mask = None
        batch_size = plan.num_sequences
        speculative = self._may_draft(plan)
        history_pages = max(int(np.diff(group.block_indptr).max()) for group in cache_plan.groups)
        required_length = (
            int(np.max(plan.positions)) + 1 + self.cache_layout.decode_write_extra_tokens
        )
        if speculative:
            required_length += self.speculative_draft_tokens
        shape = self._select_cuda_graph(
            "speculative" if speculative else "decode",
            match=lambda candidate: (
                candidate[0] >= batch_size
                and candidate[1] >= required_length
                and (candidate[1] + PAGE_TOKENS - 1) // PAGE_TOKENS >= history_pages
            ),
        )
        if shape is None:
            return None
        padding = shape[0] - batch_size
        inputs: dict[str, object] = {
            "token_ids": np.pad(plan.token_ids, (0, padding)),
            "positions": np.pad(plan.positions, (0, padding), constant_values=1),
        }
        inputs.update(
            self._cache.graph_plan_inputs(self._graph_device_caches[shape], cache_plan)
        )
        inputs.update(pad_sampling_inputs(self._sampler, plan, self.vocab_size, padding))
        if speculative:
            sequence_ids = [int(sequence) for sequence in plan.sequence_ids]
            if any(sequence not in self._draft_hidden for sequence in sequence_ids):
                staging = TensorStager(self.device)
                self._initialize_drafts(
                    plan,
                    self._cache.tensorize(cache_plan, staging),
                    staging.device("initial_anchors", plan.token_ids, torch.long),
                    staging.device("initial_positions", plan.positions, torch.long),
                )
            inputs["draft_hidden"] = self._persistent_draft_hidden(sequence_ids, shape[0])
        completion = self._enqueue_graph_output(
            plan, shape, inputs, feedback=feedback, asynchronous=enqueue, speculative=speculative
        )
        return completion if enqueue else completion.result()

    def _enqueue_graph_output(
        self, plan, shape, inputs, *, feedback=None, asynchronous=True, speculative=None
    ):
        """Replay one decode graph and wrap its device outputs in a completion.

        ``speculative`` picks the drafting graph; a device continuation (``feedback``)
        stays in the mode it began in: drafting feedback carries the drafter seed."""
        if feedback is not None:
            mode_of_feedback = feedback.draft_hidden is not None
            if speculative is not None and speculative != mode_of_feedback:
                raise RuntimeError("a device continuation cannot change decode mode")
            speculative = mode_of_feedback
        if speculative is None:
            raise RuntimeError("Qwen4 graph output needs its decode mode")
        sequence_ids = tuple(map(int, plan.sequence_ids))
        if feedback is not None:
            inputs.update(feedback.inputs())
        if speculative:
            self._run_cuda_graph("speculative", shape, inputs)
            acceptance = self._spec_acceptance[shape]
            logits = self._spec_logits[shape]
            next_seed = self._spec_next_seed[shape].clone()
            graph_inputs = self._spec_feedback_inputs[shape]
        else:
            self._run_cuda_graph("decode", shape, inputs)
            acceptance = self._graph_acceptance[shape]
            logits = self._graph_logits[shape]
            next_seed = None
            graph_inputs = self._feedback_graph_inputs[shape]
        base = acceptance.feedback()
        state = (
            feedback.continuation
            if feedback is not None
            else self._continuation.begin(sequence_ids, shape, graph_inputs)
        )
        completion = _Completion(
            self,
            sequence_ids,
            None,
            acceptance.tokens,
            acceptance.counts,
            _Feedback(base.token_ids, base.positions, state, None, next_seed),
            rows=plan.num_sequences,
            device=self.device,
            stats=self._speculation if speculative else None,
            next_hidden=next_seed,
            plan=plan,
            scores=score_completion(logits, acceptance, plan),
        )
        # A later conservative plan can advance by the Engine's maximum output
        # width: drain before it could exceed this graph's token capacity.
        maximum = self.runner_config.max_accepted_per_step
        if np.any(
            np.asarray(plan.positions, dtype=np.int64)
            + 2 * maximum
            + self.cache_layout.decode_write_extra_tokens
            > shape[1]
        ):
            completion.feedback = None
            self._continuation.drain(state)
        if asynchronous:
            self._async_enqueues = getattr(self, "_async_enqueues", 0) + 1
            self._async_continuations = getattr(self, "_async_continuations", 0) + int(
                feedback is not None
            )
        return completion

    def release(self, sequence_ids: list[int]) -> None:
        super().release(sequence_ids)


__all__ = ["Qwen4CudaRunner"]
