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

Draft length per load: a decode batch drafts only while it has at most
``speculative_max_batch`` rows and every row is drafter-complete (its drafter KV,
stored streams and seed cover every position so far). The state atom's
``drafter_complete`` flag records it, and prefix-cache snapshots copy it with the
rest of the atom. A prompt step of at most ``speculative_max_batch`` rows runs the
drafter's prompt pass; its rows are complete when they start at position 0 or the
state they continue from (their own, or a prefix-cache hit's snapshot) is. A larger
prompt step skips the pass and its rows are not complete. A decode batch that does
not draft takes the ordinary one-token graphs, clears its rows' flags, and its rows
never draft again. So the drafter never reads a KV entry no drafter pass wrote.
Larger batches verify k + 1 rows per sequence through MoE and attention that are not
faster per row.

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
from resin.backend.cuda.metrics import observe_execution
from resin.backend.cuda.runner import (
    CudaRunner,
    capture_sampling_inputs,
    forward_paged,
    graph_sample,
    pad_sampling_inputs,
)
from resin.backend.cuda.scoring import format_output, prompt_scores, score_completion
from resin.backend.cuda.slab import graph_scratch_parent_count
from resin.backend.cuda.staging import TensorStager
from resin.backend.cuda.state import execute_state
from resin.backend.speculative import SpeculativeStats
from resin_models_cuda.qwen3_5.attention import PagedAttentionRuntime
from resin_models_cuda.qwen3_5.cuda import Qwen3_5CudaRunner, _Completion, _Feedback
from resin_models_cuda.qwen4.attention import (
    QsaGeometry,
    QsaPromptPart,
    QsaPromptRun,
    QsaSparseRun,
    QsaSplitPromptRun,
    eager_decode_wrapper,
    graph_buffers,
    sigmoid_gate,
)
from resin_models_cuda.qwen4.cache import (
    PAGE_TOKENS,
    STATE_GROUP,
    TARGET_GROUP,
    Qwen4CacheArena,
    Qwen4CacheGeometry,
    Qwen4DeviceCache,
    packed_cache,
    select_rows,
    state_block_tokens,
)
from resin_models_cuda.qwen4.checkpoint import (
    DEFAULT_MODEL,
    load_model,
    resolve_model_path,
)
from resin_models_cuda.qwen4.gdn_prefill import prefill_mode as gdn_prefill_mode
from resin_models_cuda.qwen4.indexing import dense_head_length, state_after
from resin_models_cuda.qwen4.packing import InteriorCheckpoints, PackedRows, draft_prefill_plan
from resin_models_cuda.qwen4.pdl import decode_pdl
from resin_models_cuda.qwen4.prefill_graphs import (
    PrefillLayerGraphs,
    activation_reserve_use,
    region_buffer_bytes,
)
from resin_models_cuda.qwen4.qsa_decode import decode_mode as qsa_decode_mode
from resin_models_cuda.qwen4.qsa_decode import split_max_rows as qsa_split_max_rows
from resin_models_cuda.qwen4.qsa_prefill import QsaTiledPromptRun
from resin_models_cuda.qwen4.qsa_prefill import prefill_mode as qsa_prefill_mode

if TYPE_CHECKING:
    from resin import BatchPlan, ForwardOutput

_LOG = logging.getLogger(__name__)
_CACHE_WORKSPACE_BYTES = 512 * 1024**2
_ACTIVATION_RESERVE_BYTES = 12 * 1024**3
_QSA_WORKSPACE_BYTES = 128 * 1024**2
# Crossover for fused per-query QsaSplitPromptRun vs amortized per-row QsaPromptRun.
_QSA_SPLIT_PROMPT_MAX_PER_ROW = 32
_QSA_SPLIT_PROMPT_MAX_TOTAL = 256
# Full-model CUDA graph for short continuation/cache-hit prefills (context > 0).
_SHORT_PREFILL_MAX_TOKENS = 16
_SHORT_PREFILL_MAX_BATCH = 2
SPEC_MAX_BATCH_ENV = "RESIN_QWEN4_SPEC_MAX_BATCH"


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


def _has_sampling_filter(sampling_inputs: dict[str, object], vocab_size: int) -> bool:
    """Whether any row in staged host sampling inputs requests top-k or top-p filtering."""
    mask = sampling_inputs.get("sampling_stochastic_mask")
    if not mask:
        return False
    top_ks = sampling_inputs.get("sampling_top_ks")
    top_ps = sampling_inputs.get("sampling_top_ps")
    if top_ks is None or top_ps is None:
        return False
    return any(
        bool(stoch) and (int(top_k) < vocab_size or float(top_p) < 1.0)
        for stoch, top_k, top_p in zip(mask, top_ks, top_ps, strict=True)  # type: ignore[arg-type]
    )


def _graph_sample_unfiltered(sampler, logits: torch.Tensor, sampling, step: int) -> torch.Tensor:
    """Graph-safe fast-path sampler for greedy/unfiltered batches without prepare_filters."""
    if hasattr(sampler, "sample_tensors"):
        if logits.ndim == 3:
            return sampler.sample_block(logits, sampling, start_step=step, filtered=False)
        if step == 0:
            return sampler.sample_tensors(logits, sampling, filtered=False)
        from resin.backend.cuda.sampling import SamplingTensors
        from resin.backend.sampling import SAMPLING_OFFSET_STRIDE

        shifted = SamplingTensors(
            sampling.temperatures,
            sampling.top_ps,
            sampling.top_ks,
            sampling.seeds,
            sampling.offsets + step * SAMPLING_OFFSET_STRIDE,
            sampling.stochastic_mask,
        )
        return sampler.sample_tensors(logits, shifted, filtered=False)
    if logits.ndim == 3:
        return sampler.sample_block(logits, sampling, start_step=step)
    return graph_sample(sampler, logits, sampling, step)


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
        (RESIN_QWEN4_QSA_DECODE=split, up to RESIN_QWEN4_QSA_SPLIT_MAX_ROWS query rows) or
        FlashInfer then the PyTorch gate."""
        batch, tokens, heads, dim = query.shape
        if not self.split or (self.split_rows is not None and batch * tokens > self.split_rows):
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


class _PackedAttention:
    """Attention of one packed prompt forward ([1, T] queries over many rows).

    ``dense`` is one ragged FlashInfer prefill over every row's dense head
    (``dense_tokens``, or None when every token is dense); ``sparse`` is
    (token indices, ``QsaPromptRun``) over every remaining query, or None.
    """

    def __init__(self, dense, dense_tokens: torch.Tensor | None, sparse) -> None:
        if dense is None and sparse is None:
            raise ValueError("packed attention has no rows")
        if dense is None and dense_tokens is not None:
            raise ValueError("dense token indices without a dense plan")
        self.dense, self.dense_tokens, self.sparse = dense, dense_tokens, sparse

    def run_gated(self, layer, query, gate, index_query, norm_weight, eps):
        if self.sparse is not None and isinstance(
            self.sparse[1], (QsaSplitPromptRun, QsaTiledPromptRun)
        ):
            tokens, sparse = self.sparse
            if self.dense is None and tokens is None:
                return sparse.run_gated(
                    layer, query[0], gate[0], index_query[0], norm_weight, eps
                )[None]
            output = torch.empty(
                (query.shape[1], query.shape[2] * query.shape[3]),
                dtype=query.dtype,
                device=query.device,
            )
            if self.dense is not None:
                dense_q = query[0].index_select(0, self.dense_tokens)[None]
                dense_g = gate[0].index_select(0, self.dense_tokens)[None]
                output.index_copy_(
                    0,
                    self.dense_tokens,
                    sigmoid_gate(self.dense.run(dense_q, layer), dense_g)[0],
                )
            sparse_q = query[0] if tokens is None else query[0].index_select(0, tokens)
            sparse_g = gate[0] if tokens is None else gate[0].index_select(0, tokens)
            sparse_iq = (
                index_query[0] if tokens is None else index_query[0].index_select(0, tokens)
            )
            part = sparse.run_gated(layer, sparse_q, sparse_g, sparse_iq, norm_weight, eps)
            if tokens is None:
                return part[None]
            output.index_copy_(0, tokens, part)
            return output[None]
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
            if isinstance(sparse, (QsaSplitPromptRun, QsaTiledPromptRun)):
                raise TypeError(
                    f"{type(sparse).__name__} fuses the output gate and requires run_gated"
                )
            part = sparse.run(
                layer,
                query[0] if tokens is None else query[0].index_select(0, tokens),
                index_query[0] if tokens is None else index_query[0].index_select(0, tokens),
                norm_weight,
                eps,
            )
            if tokens is None:
                return part[None]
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
        # Sequences whose drafter KV and stored target streams cover every position
        # so far (the host's copy of their live atoms' drafter_complete flags, read
        # back after each prompt step): a prompt that started at position 0, or on a
        # prefix-cache snapshot whose flag was set, and took no ordinary decode step
        # since. A sequence that leaves it never drafts again.
        self._drafting: set[int] = set()
        # Per-slot mask of interior prefill checkpoints materialized directly during
        # the current forward, consumed by execute_state after _prefill.
        self._prefill_checkpoint_done: list[bool] | None = None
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
        # Decode-step QSA attention (and short-tail packed prompt QSA via
        # QsaSplitPromptRun): FlashInfer or the split-KV kernels of qsa_decode.py.
        self._qsa_split = qsa_decode_mode() == "split"
        self._qsa_split_rows = qsa_split_max_rows()
        self._qsa_pdl = decode_pdl()
        self._qsa_prefill_fused = qsa_prefill_mode() == "fused"
        self._gdn_prefill_mode = gdn_prefill_mode()
        from resin_models_cuda.qwen4.gdn_fused import fused_decode_enabled

        short_prefill_max_batch = min(_SHORT_PREFILL_MAX_BATCH, max_batch_size)
        if drafting:
            assert speculative_max_batch is not None
            short_prefill_max_batch = min(short_prefill_max_batch, speculative_max_batch)
        short_prefill_enabled = (
            self.cuda_graph_prefill != "disabled"
            and self.cuda_graph_decode != "disabled"
            and self._qsa_split
            and (
                self._qsa_split_rows is None
                or self._qsa_split_rows
                >= short_prefill_max_batch * (_SHORT_PREFILL_MAX_TOKENS + 1)
            )
            and fused_decode_enabled()
        )
        short_prefill_shapes = (
            tuple((batch, self.max_seq_len) for batch in range(1, short_prefill_max_batch + 1))
            if short_prefill_enabled
            else ()
        )
        # GDN deferred-commit buffers of the verify block (drafting batches only).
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
        self._conv_pending = (
            torch.empty(
                (
                    config.linear_layer_count,
                    speculative_max_batch,
                    speculative_draft_tokens + 1,
                    config.linear_conv_dim,
                ),
                dtype=torch.bfloat16,
                device=self.device,
            )
            if drafting
            else None
        )
        self._short_prefill_pending = (
            torch.empty(
                (
                    config.linear_layer_count,
                    short_prefill_max_batch,
                    _SHORT_PREFILL_MAX_TOKENS - 1,
                    config.linear_num_value_heads,
                    config.linear_key_head_dim + config.linear_value_head_dim + 2,
                ),
                dtype=torch.float32,
                device=self.device,
            )
            if short_prefill_shapes
            else None
        )
        self._short_prefill_conv_pending = (
            torch.empty(
                (
                    config.linear_layer_count,
                    short_prefill_max_batch,
                    _SHORT_PREFILL_MAX_TOKENS,
                    config.linear_conv_dim,
                ),
                dtype=torch.bfloat16,
                device=self.device,
            )
            if short_prefill_shapes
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
        self._short_prefill_logits: dict[GraphShape, torch.Tensor] = {}
        self._short_prefill_complete: dict[GraphShape, torch.Tensor] = {}
        self._short_prefill_next_seed: dict[GraphShape, torch.Tensor] = {}
        self._graph_rotary = {}
        self._continuation = CudaContinuation()

        self.cache_geometry = Qwen4CacheGeometry.from_config(
            config,
            include_mtp=drafting,
            state_block_tokens=state_block_tokens(),
        )
        torch.cuda.synchronize(self.device)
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
        capacity = plan_cache_capacity(
            total_memory,
            free_memory,
            gpu_memory_utilization,
            self.cache_geometry.slab_bytes,
            reserved_parent_count=reserved,
            overhead_bytes=_CACHE_WORKSPACE_BYTES + _ACTIVATION_RESERVE_BYTES + region_bytes,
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
            self.cache_capacity_plan.allocation_bytes + _CACHE_WORKSPACE_BYTES + region_bytes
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
        _LOG.info(
            "qwen4 QSA/GDN modes: qsa_decode=%s (rows <= %s), qsa_prefill=%s, gdn_prefill=%s, PDL=%s",
            "split-KV" if self._qsa_split else "flashinfer",
            "any" if self._qsa_split_rows is None else self._qsa_split_rows,
            "fused" if self._qsa_prefill_fused else "reference",
            self._gdn_prefill_mode,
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
        if any(shape[1] <= speculative_draft_tokens + 1 for shape in speculative_shapes):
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
                "short_prefill": CudaGraphMode(
                    short_prefill_shapes,
                    self._new_short_prefill_graph_step,
                    self._short_prefill_graph_capture_inputs,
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
        self.runner_config = RunnerConfig(
            max_batch_tokens=self.prefill_chunk_size,
            prefill_chunk_size=self.prefill_chunk_size,
            continuation_prefill=True,
            max_accepted_per_step=speculative_draft_tokens + 1,
            cache_layout=self.cache_layout,
        )
        # Read-back of what this runner serves (the engine log keeps it).
        _LOG.warning(
            "Qwen4 runner: draft_tokens=%d (drafter: %s), drafting decode batches <= %s, "
            "speculative graph shapes %s, short_prefill graph shapes %s, state_block_tokens=%d, "
            "in_chunk_prefill_checkpoint=%s, private_boundary_block=%s",
            speculative_draft_tokens,
            "checkpoint MTP head" if drafting else "none",
            speculative_max_batch,
            speculative_shapes,
            short_prefill_shapes,
            self.cache_geometry.state_block_tokens,
            os.environ.get("RESIN_IN_CHUNK_PREFILL_CHECKPOINT", "0"),
            self.cache_geometry.include_mtp,
        )

    def _warmup_triton_helpers(self) -> None:
        """Compile state/block copy and short-prefill GDN Triton kernels ahead of time."""
        from resin.backend.cuda.state_triton import compile_state_copies
        from resin_models_cuda.qwen4.gdn_prefill import compile_gdn_varlen_recurrent

        compile_state_copies(self._cache.state_blocks[STATE_GROUP])
        if self.cache_geometry.include_mtp:
            compile_state_copies(self._cache.block_storage[TARGET_GROUP])
        compile_gdn_varlen_recurrent(
            self.device,
            num_key_heads=self.config.linear_num_key_heads,
            num_value_heads=self.config.linear_num_value_heads,
            key_dim=self.config.linear_key_head_dim,
            value_dim=self.config.linear_value_head_dim,
        )

    def capture_cuda_graphs(self):
        """Capture every mode, then measure the device memory the captures took against the
        activation reserve the KV pool was planned around (an error past it). Read back in the
        engine log: the prompt graphs' largest bucket sets the size of the region captures."""
        self._warmup_triton_helpers()
        stats = super().capture_cuda_graphs()
        torch.cuda.synchronize(self.device)
        free_after, _ = torch.cuda.mem_get_info(self.device)
        used = activation_reserve_use(
            self._free_at_plan, free_after, self._planned_bytes, _ACTIVATION_RESERVE_BYTES
        )
        _LOG.warning(
            "Qwen4 graph capture memory: %.2f GiB of the %.2f GiB activation reserve "
            "(prompt graphs up to %d rows; torch peak reserved %.2f GiB)",
            used / 1024**3,
            _ACTIVATION_RESERVE_BYTES / 1024**3,
            max(self._prefill_layers.buckets, default=0),
            torch.cuda.max_memory_reserved(self.device) / 1024**3,
        )
        return stats

    # ------------------------------------------------------------------ helpers
    def _block_rotary(self, num_blocks: int) -> tuple[torch.Tensor, torch.Tensor]:
        starts = torch.arange(num_blocks, device=self.device) * self.qsa.block
        return self._model.language_model.rotary(starts, torch.bfloat16)

    def _sparse(
        self, cache, positions, num_blocks, *, graph=None, rotary=None, queries_per_row=None
    ):
        run = QsaSparseRun(
            cache,
            self.qsa,
            positions,
            num_blocks,
            eager_wrapper=None if graph is not None else self._qsa_eager,
            graph=graph,
            queries_per_row=queries_per_row,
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

    def _qsa_part(self, cache, positions, host_positions, last) -> QsaPromptPart:
        num_blocks = (last + 1) // self.qsa.block
        run = QsaSparseRun(
            cache, self.qsa, positions, num_blocks, eager_wrapper=self._qsa_eager
        )
        return QsaPromptPart(run, tuple(host_positions), self._block_rotary(num_blocks))

    def _packed_attention(self, cache, packing: PackedRows, contexts, positions):
        """Each row's head (queries that keep every block, position <= dense limit)
        joins one ragged dense causal prefill; every later query joins one QSA run
        planned once for the forward (rows whose tail is one query share a
        decode-style selector, longer tails select per row). Short packed prompts
        under split-KV QSA skip the dense FlashInfer split entirely."""
        device = self.device
        if (
            self._qsa_split
            and device.type == "cuda"
            and packing.max_row_len <= _QSA_SPLIT_PROMPT_MAX_PER_ROW
            and packing.tokens <= _QSA_SPLIT_PROMPT_MAX_TOTAL
        ):
            max_pos = max(
                contexts[row] + (end - start) - 1
                for row, (start, end) in enumerate(zip(packing.starts, packing.ends, strict=True))
            )
            num_blocks = max(1, (max_pos + 1) // self.qsa.block)
            split_run = QsaSplitPromptRun(
                cache,
                self.qsa,
                packing.token_rows,
                positions,
                num_blocks,
                self._block_rotary(num_blocks),
                pdl=self._qsa_pdl,
            )
            return _PackedAttention(None, None, (None, split_run))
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

        def long_tensor(values):
            return torch.tensor(values, dtype=torch.long, device=device)

        prepared = dense_tokens = None
        if dense:
            lengths = tuple(dense_lengths)
            prepared = self._attention.prepare(
                cache if len(dense) == packing.count else select_rows(cache, long_tensor(dense)),
                group_index=TARGET_GROUP,
                layer_count=self.cache_geometry.block_units,
                sequence_lengths=long_tensor(
                    [contexts[row] + length for row, length in zip(dense, lengths, strict=True)]
                ),
                tokens=sum(lengths),
                softmax_scale=self.softmax_scale,
                query_lengths=lengths,
            )
            if sum(lengths) != packing.tokens:
                dense_tokens = long_tensor(
                    [
                        token
                        for row, length in zip(dense, lengths, strict=True)
                        for token in range(packing.starts[row], packing.starts[row] + length)
                    ]
                )
        parts, sparse_tokens = [], []

        def position_of(row, token):
            return contexts[row] + token - packing.starts[row]

        sparse_groups: list[tuple[int, list[int]]] = []
        for row in single:
            sparse_groups.append((row, [packing.ends[row] - 1]))
        for row, first in multi:
            sparse_groups.append((row, list(range(first, packing.ends[row]))))

        sparse = None
        if sparse_groups:
            max_sparse_per_row = max(len(tokens) for _, tokens in sparse_groups)
            total_sparse = sum(len(tokens) for _, tokens in sparse_groups)
            if (
                self._qsa_split
                and device.type == "cuda"
                and max_sparse_per_row <= _QSA_SPLIT_PROMPT_MAX_PER_ROW
                and total_sparse <= _QSA_SPLIT_PROMPT_MAX_TOTAL
            ):
                ordered_tokens: list[int] = []
                query_rows_host: list[int] = []
                max_pos = 0
                for row, tokens in sorted(sparse_groups, key=lambda item: item[0]):
                    ordered_tokens.extend(tokens)
                    query_rows_host.extend([row] * len(tokens))
                    max_pos = max(max_pos, position_of(row, tokens[-1]))
                num_blocks = (max_pos + 1) // self.qsa.block
                identity_order = (
                    prepared is None and ordered_tokens == list(range(packing.tokens))
                )
                sparse_index = None if identity_order else long_tensor(ordered_tokens)
                sparse_positions = (
                    positions
                    if sparse_index is None
                    else positions.index_select(0, sparse_index)
                )
                split_run = QsaSplitPromptRun(
                    cache,
                    self.qsa,
                    long_tensor(query_rows_host),
                    sparse_positions,
                    num_blocks,
                    self._block_rotary(num_blocks),
                    pdl=self._qsa_pdl,
                )
                sparse = (sparse_index, split_run)
            elif self._qsa_prefill_fused and device.type == "cuda":
                ordered_tokens = []
                row_spans: list[tuple[int, int, int, int]] = []
                max_nb = 0
                for row, tokens in sorted(sparse_groups, key=lambda item: item[0]):
                    first_idx = len(ordered_tokens)
                    ordered_tokens.extend(tokens)
                    row_nb = (position_of(row, tokens[-1]) + 1) // self.qsa.block
                    row_spans.append((row, first_idx, len(ordered_tokens), row_nb))
                    if row_nb > max_nb:
                        max_nb = row_nb
                identity_order = (
                    prepared is None and ordered_tokens == list(range(packing.tokens))
                )
                sparse_index = None if identity_order else long_tensor(ordered_tokens)
                sparse_positions = (
                    positions
                    if sparse_index is None
                    else positions.index_select(0, sparse_index)
                )
                tiled_run = QsaTiledPromptRun(
                    cache,
                    self.qsa,
                    row_spans,
                    sparse_positions,
                    self._block_rotary(max_nb),
                    pdl=self._qsa_pdl,
                )
                sparse = (sparse_index, tiled_run)
            else:
                if single:
                    tokens = [packing.ends[row] - 1 for row in single]
                    host = [
                        position_of(row, token)
                        for row, token in zip(single, tokens, strict=True)
                    ]
                    parts.append(
                        self._qsa_part(
                            select_rows(cache, long_tensor(single)),
                            positions.index_select(0, long_tensor(tokens)),
                            host,
                            max(host),
                        )
                    )
                    sparse_tokens.extend(tokens)
                for row, first in multi:
                    tokens = list(range(first, packing.ends[row]))
                    host = [position_of(row, token) for token in tokens]
                    parts.append(
                        self._qsa_part(
                            cache.row(row),
                            positions.index_select(0, long_tensor(tokens)),
                            host,
                            host[-1],
                        )
                    )
                    sparse_tokens.extend(tokens)
                sparse = (
                    long_tensor(sparse_tokens),
                    QsaPromptRun(parts, self.qsa, self._qsa_eager),
                )
        return _PackedAttention(prepared, dense_tokens, sparse)

    # ------------------------------------------------------------------ eager
    def _extract_interior_checkpoints(
        self, plan, packing: PackedRows, context_list: list[int]
    ) -> tuple[InteriorCheckpoints | None, list[bool] | None]:
        """Identify state checkpoints strictly inside this step's packed rows."""
        groups = getattr(plan, "cache_groups", None)
        if not groups or len(groups) <= STATE_GROUP:
            return None, None
        state = getattr(groups[STATE_GROUP], "state", None)
        slots = getattr(state, "checkpoint_slots", None)
        if not slots:
            return None, None
        entries: list[tuple[int, int, int, int]] = []
        seen_rows: set[int] = set()
        done: list[bool] = []
        for _, row, prefix_length, slab, slot in slots:
            row_int = int(row)
            prefix_int = int(prefix_length)
            context = context_list[row_int]
            row_end = context + (packing.ends[row_int] - packing.starts[row_int])
            if context < prefix_int < row_end and row_int not in seen_rows:
                seen_rows.add(row_int)
                entries.append((row_int, prefix_int - context, int(slab), int(slot)))
                done.append(True)
            else:
                done.append(False)
        if not entries:
            return None, None
        return InteriorCheckpoints(packing, entries), done

    def _copy_state_checkpoints(self, storage, addresses, *, candidates, ends):
        """Certify interior checkpoints materialized during ``_prefill`` without copying,
        and delegate endpoint or decode checkpoints to ``copy_state``."""
        from resin.backend.cuda.state_triton import copy_state

        done = self._prefill_checkpoint_done
        self._prefill_checkpoint_done = None
        if done is None or not any(done):
            return copy_state(storage, addresses, candidates=candidates, ends=ends)
        if len(done) != addresses.shape[0]:
            raise RuntimeError(
                f"prefill checkpoint mask length {len(done)} disagrees with "
                f"{addresses.shape[0]} slots"
            )
        if all(done):
            return torch.ones(len(done), dtype=torch.bool, device=storage.device)
        flags = torch.tensor(done, dtype=torch.bool, device=storage.device)
        remaining = [index for index, ok in enumerate(done) if not ok]
        indices = torch.tensor(remaining, dtype=torch.long, device=storage.device)
        flags[indices] = copy_state(
            storage,
            addresses.index_select(0, indices),
            candidates=candidates.index_select(0, indices),
            ends=ends,
        )
        return flags

    def _prefill(self, plan, rows, cache, token_ids, positions) -> ForwardOutput:
        """Every prompt row in one forward over the packed ``[1, T]`` tokens."""
        self._prefill_checkpoint_done = None
        packing = PackedRows(rows, self.device)
        context_list = [int(context) for context in plan.context_lengths]
        if len(context_list) != packing.count:
            raise ValueError("Qwen4 prefill plan's context lengths disagree with its rows")
        contexts = torch.tensor(context_list, dtype=torch.long, device=self.device)
        recurrent, convolution, ple = self._initial_state(cache, contexts)
        sequences = [int(sequence) for sequence in plan.sequence_ids]
        previous_multi = complete = None
        if self.speculative_draft_tokens:
            assert self.speculative_max_batch is not None
            if len(sequences) <= self.speculative_max_batch:
                # Read before this forward stores the rows' new states: each row's
                # target stream before its chunk (the drafter's first pair), and
                # whether the state it continues from is drafter-complete (a fresh
                # row is).
                before = cache.state_slots((contexts - 1).clamp_min(0))
                previous_multi = cache.target_hidden_states[before]
                complete = (contexts == 0) | (cache.drafter_complete[before][:, 0] != 0)
            else:
                # Skip the drafter pass above the drafting batch limit: no row's
                # pages are drafter-complete.
                complete = torch.zeros_like(contexts, dtype=torch.bool)
        interior, checkpoint_done = self._extract_interior_checkpoints(
            plan, packing, context_list
        )
        attention = self._packed_attention(cache, packing, context_list, positions)
        language = self._model.language_model
        prefill_kwargs = {}
        if getattr(language, "hc_prefill", None) == "fused":
            prefill_kwargs["prefill_region"] = self._prefill_layers.run
        if interior is not None:
            prefill_kwargs["interior_checkpoints"] = interior
        hidden, recurrent, convolution, ple, multi = language(
            token_ids[None],
            positions[None],
            cache=packed_cache(cache, packing.token_rows),
            attention=attention,
            recurrent_states=recurrent,
            convolution_states=convolution,
            ple_states=ple,
            packing=packing,
            **prefill_kwargs,
        )
        logits = self._model.logits(hidden[0].index_select(0, packing.last_tokens))
        scores = (
            prompt_scores(plan, hidden[0], self._model.logits)
            if plan.needs_prompt_logprobs
            else None
        )
        last_positions = positions.index_select(0, packing.last_tokens)
        if complete is not None:
            after = cache.state_slots(last_positions)
            if previous_multi is not None:
                assert multi is not None
                cache.target_hidden_states[after] = multi[0].index_select(
                    0, packing.last_tokens
                )
            cache.drafter_complete[after] = complete.long()[:, None]
            if interior is not None:
                dest = interior.dest
                if previous_multi is not None:
                    assert multi is not None
                    cache.target_hidden_states[dest] = multi[0].index_select(
                        0, interior.last_tokens
                    )
                cache.drafter_complete[dest] = complete.index_select(
                    0, interior.row_indices
                ).long()[:, None]
        self._store_state(cache, last_positions, recurrent, convolution, ple)
        sampled = self._sample(logits, plan)
        # The first token reaches the host before the drafter's prompt pass is
        # enqueued, so that pass stays off the time to first token.
        output = format_output(logits, sampled, plan, prompt_logprobs=scores)
        flags: list[bool] = []
        if complete is not None:
            if previous_multi is None:
                flags = [False] * len(sequences)
            elif any(context > 0 for context in context_list):
                flags = complete.tolist()
            else:
                flags = [True] * len(sequences)
            self._admit_drafting(sequences, flags)
        if previous_multi is not None and any(flags):
            assert multi is not None
            draft_rows = [row for row, flag in enumerate(flags) if flag]
            self._prefill_draft(
                sequences, cache, packing, context_list, token_ids, positions, attention,
                sampled, multi[0], previous_multi, draft_rows,
            )
        self._prefill_checkpoint_done = checkpoint_done
        return output

    def _admit_drafting(self, sequences, flags: list[bool]) -> None:
        """Set ``_drafting`` to the prompt rows that are drafter-complete (``flags``:
        the rows' new ``drafter_complete`` values): a row at context 0 is when its
        step runs the drafter's prompt pass; any other row is exactly when the state
        it continued from also was (its own last chunk, or a prefix-cache snapshot)."""
        for sequence, flag in zip(sequences, flags, strict=True):
            if flag:
                self._drafting.add(sequence)
            else:
                self._drafting.discard(sequence)
                self._draft_hidden.pop(sequence, None)

    def _may_draft(self, plan, *, preserve_mixed: bool = False) -> tuple[bool, list[int]]:
        """Whether this decode step's rows draft: at most ``speculative_max_batch``
        rows, each drafter-complete (in ``_drafting``). Over ``speculative_max_batch``,
        every drafting row leaves ``_drafting`` and clears ``drafter_complete``; within
        ``speculative_max_batch``, ``preserve_mixed=True`` keeps drafting rows intact
        so a single non-drafting row never poisons unrelated rows."""
        if not self.speculative_draft_tokens:
            return False, []
        sequences = [int(sequence) for sequence in plan.sequence_ids]
        assert self.speculative_max_batch is not None
        covered = self._drafting.issuperset(sequences)
        if covered and len(sequences) <= self.speculative_max_batch:
            return True, []
        if preserve_mixed and len(sequences) <= self.speculative_max_batch:
            return False, []
        leaving = [row for row, sequence in enumerate(sequences) if sequence in self._drafting]
        for sequence in sequences:
            self._drafting.discard(sequence)
            self._draft_hidden.pop(sequence, None)
        return False, leaving

    def _is_mixed_draft_batch(self, plan) -> bool:
        """True when a batch <= speculative_max_batch mixes drafting and non-drafting rows."""
        if not self.speculative_draft_tokens:
            return False
        sequences = [int(sequence) for sequence in plan.sequence_ids]
        assert self.speculative_max_batch is not None
        if len(sequences) > self.speculative_max_batch:
            return False
        has_drafting = any(sequence in self._drafting for sequence in sequences)
        return has_drafting and not self._drafting.issuperset(sequences)

    def _clear_drafter_complete(self, cache, positions, rows: list[int]) -> None:
        """Clear the live atoms' ``drafter_complete`` flags of ``rows`` (row indices of
        a decode batch at ``positions``) that stop drafting."""
        if not rows:
            return
        keep = torch.ones((len(positions), 1), dtype=torch.long, device=positions.device)
        keep[rows] = 0
        atoms = cache.state_slots(positions)
        cache.drafter_complete[atoms] = cache.drafter_complete[atoms] * keep

    def _prefill_draft(
        self, sequences, cache, packing, contexts, token_ids, positions, attention, anchors,
        multi, previous_multi, draft_rows: list[int],
    ) -> None:
        """Write the MTP drafter's KV over the drafter-complete prompt rows (``draft_rows``)
        and seed each row's first draft: the pass at position p pairs the target's multi
        stream at p with token p + 1, the last one with the token sampled after the chunk
        (``packing.draft_prefill_plan``). Every ``context > 0`` row (whether continuing a
        chunk or resuming from a prefix-cache hit) gets a pass at ``context - 1`` writing
        into its private boundary block, so a divergent suffix never reads stale drafter KV
        and never mutates shared prefix pages. Undrafted rows are excluded completely."""
        device = self.device

        def long_tensor(values):
            return torch.tensor(values, dtype=torch.long, device=device)

        all_rows = len(draft_rows) == packing.count
        if all_rows:
            draft_sequences = sequences
            draft_cache = cache
            draft_starts, draft_ends, draft_contexts = packing.starts, packing.ends, contexts
            draft_token_ids, draft_anchors = token_ids, anchors
            draft_multi, draft_prev = multi, previous_multi
        else:
            row_index = long_tensor(draft_rows)
            draft_sequences = [sequences[row] for row in draft_rows]
            draft_cache = select_rows(cache, row_index)
            draft_starts, draft_ends, draft_contexts, keep_tokens = [], [], [], []
            offset = 0
            for row in draft_rows:
                start, end = packing.starts[row], packing.ends[row]
                length = end - start
                draft_starts.append(offset)
                draft_ends.append(offset + length)
                draft_contexts.append(contexts[row])
                keep_tokens.extend(range(start, end))
                offset += length
            keep_index = long_tensor(keep_tokens)
            draft_token_ids = token_ids.index_select(0, keep_index)
            draft_anchors = anchors.index_select(0, row_index)
            draft_multi = multi.index_select(0, keep_index)
            draft_prev = previous_multi.index_select(0, row_index)

        draft = draft_prefill_plan(draft_starts, draft_ends, draft_contexts)
        ids = torch.cat((draft_token_ids, draft_anchors.to(draft_token_ids.dtype))).index_select(
            0, long_tensor(draft.ids)
        )
        streams = torch.cat((draft_prev, draft_multi)).index_select(
            0, long_tensor(draft.streams)
        )
        if all_rows and all(context == 0 for context in draft_contexts):
            # Same rows, spans and positions as the target forward.
            draft_positions, draft_packing, draft_attention = positions, packing, attention
        else:
            draft_positions = long_tensor(draft.positions)
            draft_packing = PackedRows(draft.spans, device)
            draft_attention = self._packed_attention(
                draft_cache, draft_packing, list(draft.firsts), draft_positions
            )
        hidden, draft_multi_out = self._draft_forward(
            packed_cache(draft_cache, draft_packing.token_rows),
            ids[None],
            streams[None],
            draft_positions[None],
            draft_attention,
        )
        seeds = long_tensor(draft.seeds)
        seed = torch.cat(
            (hidden[0].index_select(0, seeds), draft_multi_out[0].index_select(0, seeds)), dim=-1
        )
        for row, sequence in enumerate(draft_sequences):
            self._draft_hidden[sequence] = seed[row]

    def _decode_hidden(self, cache, token_ids, positions, attention, *, return_multi: bool = False):
        previous = (positions - 1).clamp_min(0)
        hidden, _, _, _, multi = self._model.language_model(
            token_ids[:, None],
            positions[:, None],
            cache=cache,
            attention=attention,
            recurrent_pool=cache.recurrent_pool(previous, positions),
        )
        if return_multi:
            return hidden[:, -1], None if multi is None else multi[:, -1]
        return hidden[:, -1]

    def _preserve_drafting_rows(
        self, plan, cache, positions, sampled, multi, preserve_rows: list[int], num_blocks: int
    ) -> None:
        """Keep drafter-complete rows' MTP KV, stored streams and seeds intact across a mixed step."""
        row_index = torch.tensor(preserve_rows, dtype=torch.long, device=self.device)
        keep_positions = positions.index_select(0, row_index)
        keep_tokens = sampled.index_select(0, row_index)
        keep_multi = multi.index_select(0, row_index)
        keep_cache = select_rows(cache, row_index)
        slots = keep_cache.state_slots(keep_positions)
        keep_cache.target_hidden_states[slots] = keep_multi
        attention = self._sparse(keep_cache, keep_positions, num_blocks)
        draft_hidden, draft_multi = self._draft_forward(
            keep_cache,
            keep_tokens[:, None],
            keep_multi[:, None],
            keep_positions[:, None],
            attention,
        )
        seed = torch.cat((draft_hidden[:, 0], draft_multi[:, 0]), dim=-1)
        sequences = [int(sequence) for sequence in plan.sequence_ids]
        for idx, row in enumerate(preserve_rows):
            self._draft_hidden[sequences[row]] = seed[idx].clone()

    def _ordinary_decode(
        self, plan, cache, anchors, positions, *, preserve_rows: list[int] = ()
    ) -> ForwardOutput:
        num_blocks = max(1, (int(positions.max()) + 1) // self.qsa.block)
        attention = self._sparse(cache, positions, num_blocks)
        if preserve_rows:
            hidden, multi = self._decode_hidden(
                cache, anchors, positions, attention, return_multi=True
            )
        else:
            hidden, multi = self._decode_hidden(cache, anchors, positions, attention), None
        logits = self._model.logits(hidden)
        sampled = self._sample(logits, plan)
        output = format_output(logits, sampled, plan)
        if preserve_rows:
            if multi is not None and self._model.mtp is not None:
                self._preserve_drafting_rows(
                    plan, cache, positions, sampled, multi, list(preserve_rows), num_blocks
                )
            else:
                sequences = [int(sequence) for sequence in plan.sequence_ids]
                for row in preserve_rows:
                    self._drafting.discard(sequences[row])
                    self._draft_hidden.pop(sequences[row], None)
                self._clear_drafter_complete(cache, positions, list(preserve_rows))
        return output

    def _eager_forward(self, plan, rows, cache, token_ids, positions):
        if plan.phase == BatchPhase.PREFILL:
            with self._prefill_graphs():
                return self._prefill(plan, rows, cache, token_ids, positions)
        drafting, leaving = self._may_draft(plan, preserve_mixed=True)
        if drafting:
            return self._speculative_decode(plan, cache, token_ids, positions)
        preserve = [
            row
            for row, sequence in enumerate(plan.sequence_ids)
            if int(sequence) in self._drafting
        ]
        self._clear_drafter_complete(cache, positions, leaving)
        return self._ordinary_decode(plan, cache, token_ids, positions, preserve_rows=preserve)

    # ------------------------------------------------------------ speculation
    @torch.inference_mode()
    def _initialize_drafts(self, plan, cache, anchors, positions):
        """Seed drafting sequences that have none: the MTP head on (anchor, target
        multi stream at P - 1) at P - 1. A prompt step's drafter pass seeds its rows;
        this covers a row whose seed was never harvested (its last prompt chunk)."""
        sequence_ids = tuple(map(int, plan.sequence_ids))
        missing = [row for row, sequence in enumerate(sequence_ids) if sequence not in self._draft_hidden]
        if not missing:
            return
        previous = (positions - 1).clamp_min(0)
        multi = cache.target_hidden_states[cache.state_slots(previous)]
        attention = self._sparse(
            cache, previous, max(1, (int(previous.max()) + 1) // self.qsa.block)
        )
        hidden, multi = self._draft_forward(
            cache, anchors[:, None], multi[:, None], previous[:, None], attention
        )
        seed = torch.cat((hidden[:, 0], multi[:, 0]), dim=-1)
        for row in missing:
            self._draft_hidden[sequence_ids[row]] = seed[row].clone()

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

    def _commit_draft_state(
        self, cache, pool, positions, multi, windows, ple, accepted, conv_pending=None
    ):
        """Store the state after each row's last accepted token at its position."""
        config, geometry = self.config, self.cache_geometry
        committed = positions + accepted
        slots = cache.state_slots(committed)
        if windows is None:
            from resin_models_cuda.qwen4.gdn_fused import gdn_verify_commit

            if conv_pending is None:
                raise RuntimeError("fused GDN commit requires conv_pending")
            slabs, slot_ids = slots
            rec_stride = cache.recurrent_states.stride()
            conv_stride = cache.convolution_states.stride()
            gdn_verify_commit(
                pool,
                conv_pending,
                config.linear_layer_count,
                pool.destination,
                slabs * rec_stride[0] + slot_ids * rec_stride[1],
                slabs * conv_stride[0] + slot_ids * conv_stride[1],
                accepted,
                num_value_heads=config.linear_num_value_heads,
                key_dim=config.linear_key_head_dim,
                value_dim=config.linear_value_head_dim,
                conv_dim=config.linear_conv_dim,
                conv_width=config.linear_conv_kernel_dim,
            )
        else:
            from resin_models_cuda.qwen3_5.gdn_decode import gdn_commit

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

    def _draft_step(self, cache, anchors, positions, seed, sample, attention) -> _DraftStep:
        """Draft k tokens, verify them with the target, commit, reseed.

        ``attention(kind, query_positions)`` gives the QSA run for one query per row
        (kind "draft") or the verify block's k + 1 queries per row ("verify").
        Draft j and the target's column j sample at the same offset (step j)."""
        k = self.speculative_draft_tokens
        hidden, multi = seed[:, : self.config.hidden_size], seed[:, self.config.hidden_size :]
        columns = []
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
            columns.append(sample(self._model.logits(hidden), step))
        drafts = torch.stack(columns, dim=1)
        verify_ids = torch.cat((anchors[:, None], drafts), dim=1)
        verify_positions = positions[:, None] + self._verify_offsets
        previous = (positions - 1).clamp_min(0)
        assert self._pending is not None
        pool = replace(
            cache.recurrent_pool(previous, positions), pending=self._pending[:, : len(positions)]
        )
        conv_pending_all = getattr(self, "_conv_pending", None)
        conv_pending = None if conv_pending_all is None else conv_pending_all[:, : len(positions)]
        verify_attention = attention("verify", verify_positions.reshape(-1))
        verify_kwargs = {"conv_pending": conv_pending} if conv_pending is not None else {}
        target_hidden, target_multi, windows, ple = self._model.language_model.verify(
            verify_ids, verify_positions, cache, verify_attention, pool, **verify_kwargs
        )
        logits = self._model.logits(target_hidden)
        targets = sample(logits, 0)
        acceptance = DeviceAcceptance.from_samples(drafts, targets, positions)
        accepted = acceptance.accepted_drafts
        self._commit_draft_state(
            cache, pool, positions, target_multi, windows, ple, accepted, conv_pending
        )
        # Rewrite the drafter's KV over the block from the target's streams; the
        # output at the last accepted token seeds the next step. Columns past it
        # are rewritten by a later step before anything reads them.
        repaired, repaired_multi = self._draft_forward(
            cache, acceptance.tokens, target_multi, verify_positions, verify_attention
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
        k = self.speculative_draft_tokens
        sequence_ids = tuple(map(int, plan.sequence_ids))
        self._initialize_drafts(plan, cache, anchors, positions)
        seed = self._persistent_draft_hidden(sequence_ids, len(sequence_ids))
        num_blocks = max(1, (int(positions.max()) + k + 1) // self.qsa.block)
        rotary = self._block_rotary(num_blocks)

        def attention(kind, query_positions):
            return self._sparse(
                cache,
                query_positions,
                num_blocks,
                rotary=rotary,
                queries_per_row=k + 1 if kind == "verify" else None,
            )

        result = self._draft_step(
            cache,
            anchors,
            positions,
            seed,
            lambda logits, step: self._sample(logits, plan, step),
            attention,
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
        each query count has its own planned wrapper and workspace. Ordinary decode
        and a drafting step's drafter passes of one shape share one set: their graphs
        never run at once and every replay rewrites them."""
        queries = shape[0] if queries is None else queries
        buffers = self._graph_attention.get((shape, queries))
        if buffers is None:
            cache = self._graph_device_caches.get(shape)
            if cache is None:
                cache = self._cache.graph_cache(*shape)
                self._graph_device_caches[shape] = cache
            num_blocks = shape[1] // self.qsa.block
            split_handles_all = getattr(self, "_qsa_split", False) and (
                getattr(self, "_qsa_split_rows", None) is None
                or queries <= self._qsa_split_rows
            )
            if split_handles_all:
                from resin_models_cuda.qwen4.attention import split_only_graph_buffers

                buffers = split_only_graph_buffers()
            else:
                workspace = torch.empty(
                    _QSA_WORKSPACE_BYTES, dtype=torch.uint8, device=self.device
                )
                buffers = graph_buffers(queries, num_blocks, self.qsa, workspace)
            self._graph_attention[(shape, queries)] = buffers
            if shape not in self._graph_rotary:
                self._graph_rotary[shape] = self._block_rotary(num_blocks)
        return buffers

    def _new_speculative_graph_step(self, shape: GraphShape) -> CudaGraphStep:
        """One CUDA graph for a whole drafting step (see ``_draft_step``)."""
        batch_size, width = shape
        k = self.speculative_draft_tokens
        verify_buffers = self._graph_attention_for(shape, batch_size * (k + 1))
        draft_buffers = self._graph_attention_for(shape)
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
                cache, query_positions, num_blocks, graph=draft_buffers, rotary=rotary
            )

        def sample(logits, step):
            return _graph_sample_unfiltered(self._sampler, logits, sampling, step)

        def launch() -> None:
            result = self._draft_step(cache, token_ids, positions, seed, sample, attention)
            self._spec_logits[shape] = result.logits
            self._spec_acceptance[shape] = result.acceptance
            self._spec_next_seed[shape] = result.next_seed
            output_ids[:, :k].copy_(result.drafts)
            output_ids[:, k:].copy_(result.targets)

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
            attention = self._sparse(
                cache, positions, num_blocks, graph=buffers, rotary=rotary
            )
            logits = self._model.logits(
                self._decode_hidden(cache, token_ids, positions, attention)
            )
            self._graph_logits[shape] = logits
            output_ids[:, 0].copy_(_graph_sample_unfiltered(self._sampler, logits, sampling, 0))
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

    @observe_execution
    @execute_state
    def forward(self, plan: BatchPlan) -> ForwardOutput:
        self._check_cuda_graphs(plan.phase)
        self._continuation.drain()
        rows, cache_plan = self._prepare_batch(plan)
        if plan.phase == BatchPhase.PREFILL:
            with self._cuda_failure, torch.inference_mode():
                graph_output = self._short_prefill_graph_forward(plan, rows, cache_plan)
            if graph_output is not None:
                return graph_output
        return forward_paged(self, plan, rows, cache_plan)

    def _short_prefill_graph_capture_inputs(self, shape: GraphShape) -> dict[str, object]:
        batch_size, _ = shape
        t_cap = _SHORT_PREFILL_MAX_TOKENS
        positions = np.tile(np.arange(1, t_cap + 1, dtype=np.int64), (batch_size, 1))
        draft_positions = np.tile(np.arange(0, t_cap + 1, dtype=np.int64), (batch_size, 1))
        inputs: dict[str, object] = {
            "token_ids": np.zeros((batch_size, t_cap), dtype=np.int64),
            "positions": positions,
            "commit_index": np.full(batch_size, t_cap - 1, dtype=np.int64),
            "draft_positions": draft_positions,
            **capture_sampling_inputs(batch_size, self.vocab_size, unique_seeds=True),
        }
        inputs.update(self._cache.graph_shape_capture_inputs(*shape))
        return inputs

    def _new_short_prefill_graph_step(self, shape: GraphShape) -> CudaGraphStep:
        """One CUDA graph for a full short continuation/cache-hit prefill (+ MTP seed)."""
        batch_size, width = shape
        t_cap = _SHORT_PREFILL_MAX_TOKENS
        verify_buffers = self._graph_attention_for(shape, batch_size * t_cap)
        draft_buffers = (
            self._graph_attention_for(shape, batch_size * (t_cap + 1))
            if self.speculative_draft_tokens
            else None
        )
        cache = self._graph_device_caches[shape]
        rotary = self._graph_rotary[shape]
        num_blocks = width // self.qsa.block
        token_ids = torch.empty((batch_size, t_cap), dtype=torch.long, device=self.device)
        positions = torch.empty((batch_size, t_cap), dtype=torch.long, device=self.device)
        commit_index = torch.empty(batch_size, dtype=torch.long, device=self.device)
        draft_positions = torch.empty(
            (batch_size, t_cap + 1), dtype=torch.long, device=self.device
        )
        sampling = self._sampler.empty(batch_size, self.device)
        output_ids = torch.empty(batch_size, dtype=torch.long, device=self.device)
        assert self._short_prefill_pending is not None
        assert self._short_prefill_conv_pending is not None
        pending = self._short_prefill_pending[:, :batch_size]
        conv_pending = self._short_prefill_conv_pending[:, :batch_size]
        hidden_size = self.config.hidden_size
        hc_hidden_size = self.config.hc_hidden_size

        def launch() -> None:
            previous = (positions[:, 0] - 1).clamp_min(0)
            before_slots = cache.state_slots(previous)
            previous_multi = (
                cache.target_hidden_states[before_slots].clone()
                if self.speculative_draft_tokens
                else None
            )
            drafter_complete = (
                cache.drafter_complete[before_slots][:, 0] != 0
                if self.speculative_draft_tokens
                else None
            )
            pool = replace(cache.recurrent_pool(previous, positions[:, 0]), pending=pending)
            verify_attention = self._sparse(
                cache,
                positions.reshape(-1),
                num_blocks,
                graph=verify_buffers,
                rotary=rotary,
                queries_per_row=t_cap,
            )
            target_hidden, target_multi, windows, ple = self._model.language_model.verify(
                token_ids,
                positions,
                cache,
                verify_attention,
                pool,
                conv_pending=conv_pending,
            )
            state_hidden = target_multi if self.speculative_draft_tokens else target_hidden
            self._commit_draft_state(
                cache, pool, positions[:, 0], state_hidden, windows, ple, commit_index, conv_pending
            )
            if drafter_complete is not None:
                slots = cache.state_slots(positions[:, 0] + commit_index)
                cache.drafter_complete[slots] = drafter_complete.long()[:, None]
            last_hidden = target_hidden.gather(
                1, commit_index[:, None, None].expand(-1, 1, hidden_size)
            ).squeeze(1)
            logits = self._model.logits(last_hidden)
            sampled = _graph_sample_unfiltered(self._sampler, logits, sampling, 0)
            output_ids.copy_(sampled)
            self._short_prefill_logits[shape] = logits
            if self.speculative_draft_tokens:
                assert previous_multi is not None
                assert drafter_complete is not None
                assert draft_buffers is not None
                self._short_prefill_complete[shape] = drafter_complete
                seed_pos = commit_index + 1
                draft_ids = torch.cat((token_ids, sampled[:, None]), dim=1)
                draft_ids = draft_ids.scatter(1, seed_pos[:, None], sampled[:, None])
                draft_streams = torch.cat((previous_multi[:, None, :], target_multi), dim=1)
                effective_draft_positions = torch.where(
                    drafter_complete[:, None], draft_positions, -1
                )
                draft_attention = self._sparse(
                    cache,
                    effective_draft_positions.reshape(-1),
                    num_blocks,
                    graph=draft_buffers,
                    rotary=rotary,
                    queries_per_row=t_cap + 1,
                )
                draft_hidden, draft_multi_out = self._draft_forward(
                    cache,
                    draft_ids,
                    draft_streams,
                    effective_draft_positions,
                    draft_attention,
                )
                seed_idx = seed_pos[:, None, None]
                self._short_prefill_next_seed[shape] = torch.cat(
                    (
                        draft_hidden.gather(1, seed_idx.expand(-1, 1, hidden_size)).squeeze(1),
                        draft_multi_out.gather(
                            1, seed_idx.expand(-1, 1, hc_hidden_size)
                        ).squeeze(1),
                    ),
                    dim=-1,
                )

        inputs = {
            "token_ids": token_ids,
            "positions": positions,
            "commit_index": commit_index,
            "draft_positions": draft_positions,
        }
        inputs.update(self._cache.graph_device_inputs(cache))
        inputs.update(self._sampler.graph_inputs(sampling))
        return CudaGraphStep(
            inputs=inputs,
            output=output_ids,
            launch=launch,
            phase_timing=None,
            prepare=self._cache.reset_null,
        )

    @staticmethod
    def _has_interior_checkpoint(
        plan, rows: tuple[tuple[int, int], ...], context_list: list[int]
    ) -> bool:
        groups = getattr(plan, "cache_groups", None)
        if not groups or len(groups) <= STATE_GROUP:
            return False
        state = getattr(groups[STATE_GROUP], "state", None)
        slots = getattr(state, "checkpoint_slots", None)
        if not slots:
            return False
        for _, row, prefix_length, _, _ in slots:
            row_int = int(row)
            prefix_int = int(prefix_length)
            context = context_list[row_int]
            start, end = rows[row_int]
            if context < prefix_int < context + (end - start):
                return True
        return False

    def _short_prefill_graph_forward(
        self, plan: BatchPlan, rows: tuple[tuple[int, int], ...], cache_plan
    ) -> ForwardOutput | None:
        if plan.phase != BatchPhase.PREFILL or plan.needs_prompt_logprobs:
            return None
        if not self._cuda_graph_mode_enabled("short_prefill"):
            return None
        batch_size = plan.num_sequences
        if self.speculative_draft_tokens and (
            self.speculative_max_batch is None or batch_size > self.speculative_max_batch
        ):
            return None
        context_list = [int(context) for context in plan.context_lengths]
        if any(context <= 0 for context in context_list):
            return None
        lengths = [end - start for start, end in rows]
        if any(length <= 0 or length > _SHORT_PREFILL_MAX_TOKENS for length in lengths):
            return None
        if self._has_interior_checkpoint(plan, rows, context_list):
            return None
        sampling_raw = pad_sampling_inputs(self._sampler, plan, self.vocab_size, 0)
        if _has_sampling_filter(sampling_raw, self.vocab_size):
            self._cuda_graph_fallback("short_prefill", "filtered_sampling")
            return None
        history_pages = int(np.diff(cache_plan.groups[TARGET_GROUP].block_indptr).max())
        required_length = max(
            context + length for context, length in zip(context_list, lengths, strict=True)
        )
        shape = self._select_cuda_graph(
            "short_prefill",
            match=lambda candidate: (
                candidate[0] >= batch_size
                and candidate[1] >= required_length
                and (candidate[1] + PAGE_TOKENS - 1) // PAGE_TOKENS >= history_pages
            ),
        )
        if shape is None:
            return None
        batch_cap = shape[0]
        t_cap = _SHORT_PREFILL_MAX_TOKENS
        padding = batch_cap - batch_size
        token_ids = np.zeros((batch_cap, t_cap), dtype=np.int64)
        positions = np.full((batch_cap, t_cap), -1, dtype=np.int64)
        commit_index = np.zeros(batch_cap, dtype=np.int64)
        draft_positions = np.full((batch_cap, t_cap + 1), -1, dtype=np.int64)
        plan_tokens = np.asarray(plan.token_ids, dtype=np.int64)
        for row, ((start, end), context) in enumerate(zip(rows, context_list, strict=True)):
            length = end - start
            token_ids[row, :length] = plan_tokens[start:end]
            positions[row, :length] = np.arange(context, context + length, dtype=np.int64)
            commit_index[row] = length - 1
            draft_positions[row, : length + 1] = np.arange(
                context - 1, context + length, dtype=np.int64
            )
        for row in range(batch_size, batch_cap):
            positions[row, 0] = 1
            commit_index[row] = 0
        inputs: dict[str, object] = {
            "token_ids": token_ids,
            "positions": positions,
            "commit_index": commit_index,
            "draft_positions": draft_positions,
        }
        inputs.update(
            self._cache.graph_plan_inputs(self._graph_device_caches[shape], cache_plan)
        )
        inputs.update(
            sampling_raw
            if padding == 0
            else pad_sampling_inputs(self._sampler, plan, self.vocab_size, padding)
        )
        self._prefill_checkpoint_done = None
        sampled = self._run_cuda_graph("short_prefill", shape, inputs)
        logits = self._short_prefill_logits[shape][:batch_size]
        output = format_output(logits, sampled[:batch_size], plan)
        if self.speculative_draft_tokens:
            sequences = [int(sequence) for sequence in plan.sequence_ids]
            flags = self._short_prefill_complete[shape][:batch_size].tolist()
            self._admit_drafting(sequences, flags)
            next_seed = self._short_prefill_next_seed[shape]
            for row, (sequence, flag) in enumerate(zip(sequences, flags, strict=True)):
                if flag:
                    self._draft_hidden[sequence] = next_seed[row].clone()
        return output

    def _graph_forward(self, plan, cache_plan, *, enqueue=False, feedback=None):
        batch_size = plan.num_sequences
        if self._is_mixed_draft_batch(plan):
            # Mixed drafting + non-drafting batch within speculative_max_batch: run eager
            # ordinary decode with 1-token MTP catch-up so drafting rows are never poisoned.
            return None
        sampling_raw = pad_sampling_inputs(self._sampler, plan, self.vocab_size, 0)
        if _has_sampling_filter(sampling_raw, self.vocab_size):
            if getattr(self, "_cuda_graph_executor", None) is not None:
                mode = (
                    "speculative"
                    if self.speculative_draft_tokens
                    and self.speculative_max_batch is not None
                    and batch_size <= self.speculative_max_batch
                    and self._drafting.issuperset(int(s) for s in plan.sequence_ids)
                    else "decode"
                )
                self._cuda_graph_fallback(mode, "filtered_sampling")
            return None
        speculative, leaving = self._may_draft(plan)
        if leaving:
            # Eager, before the replay: the ordinary graph writes no drafter KV.
            staging = TensorStager(self.device)
            self._clear_drafter_complete(
                self._cache.tensorize(cache_plan, staging),
                staging.device("leaving_positions", plan.positions, torch.long),
                leaving,
            )
        history_pages = int(np.diff(cache_plan.groups[TARGET_GROUP].block_indptr).max())
        required_length = int(np.max(plan.positions)) + 1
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
        inputs.update(
            sampling_raw
            if padding == 0
            else pad_sampling_inputs(self._sampler, plan, self.vocab_size, padding)
        )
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
        self._drafting.difference_update(sequence_ids)


__all__ = ["Qwen4CudaRunner"]
