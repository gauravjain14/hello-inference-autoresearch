"""Qwen4 (qwen4_moe) CUDA runner: hyper-connections, PLE, GDN, QSA, FP8 MoE.

Reuses Qwen3.5's runner plumbing (plan validation, sampling, graph replay and
device continuations) with Qwen4's own model, cache atom and attention. No MTP,
no vision. KV cache is BF16; weights keep the checkpoint's numerics.

A prompt step reads every row in one forward over the packed tokens (``packing``:
varlen GDN scan, per-row conv/n-gram state, per-token page tables) instead of one
forward per row.

Attention: every prompt query that keeps every block (position <=
``(budget/4 + 1) * 4 - 2``) joins one ragged FlashInfer dense causal paged prefill
over the rows' heads. Every other query (all decode steps, prompt tails past the
limit) takes the QSA sparse path, which is the same code eagerly and inside CUDA
graphs; a prompt forward plans its QSA queries once from host positions.
"""

from __future__ import annotations

import logging
from dataclasses import replace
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
from resin.backend.cuda.scoring import format_output, prompt_scores
from resin.backend.cuda.slab import graph_scratch_parent_count
from resin.backend.speculative import SpeculativeStats
from resin_models_cuda.qwen3_5.attention import PagedAttentionRuntime
from resin_models_cuda.qwen3_5.cuda import Qwen3_5CudaRunner
from resin_models_cuda.qwen4.attention import (
    QsaGeometry,
    QsaPromptPart,
    QsaPromptRun,
    QsaSparseRun,
    eager_decode_wrapper,
    graph_buffers,
    sigmoid_gate,
)
from resin_models_cuda.qwen4.cache import (
    PAGE_TOKENS,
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
from resin_models_cuda.qwen4.indexing import dense_head_length
from resin_models_cuda.qwen4.packing import PackedRows
from resin_models_cuda.qwen4.pdl import decode_pdl
from resin_models_cuda.qwen4.qsa_decode import decode_mode as qsa_decode_mode
from resin_models_cuda.qwen4.qsa_decode import split_max_rows as qsa_split_max_rows

if TYPE_CHECKING:
    from resin import BatchPlan, ForwardOutput

_LOG = logging.getLogger(__name__)
_CACHE_WORKSPACE_BYTES = 512 * 1024**2
_ACTIVATION_RESERVE_BYTES = 12 * 1024**3
_QSA_WORKSPACE_BYTES = 128 * 1024**2


def _no_prefill_graph(shape: GraphShape):
    raise RuntimeError(f"Qwen4 captures no prompt CUDA graphs (asked for shape {shape})")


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
        if cuda_graph_prefill != "disabled":
            raise ValueError("Qwen4 runs prompt chunks eagerly (cuda_graph_prefill='disabled')")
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
            self.model_path, device=self.device
        )
        self._configure_parallel_graphs(self._model, None)
        config = self.config
        self.attention_config = config
        self.speculative_draft_tokens = 0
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
        self._speculation = SpeculativeStats(0)
        self._media_features = {}
        self._drafts, self._draft_hidden = {}, {}
        self._pending = None
        self._graph_device_caches: dict[GraphShape, Qwen4DeviceCache] = {}
        self._graph_attention = {}
        self._graph_acceptance: dict[GraphShape, DeviceAcceptance] = {}
        self._graph_logits: dict[GraphShape, torch.Tensor] = {}
        self._graph_next_hidden = {}
        self._feedback_graph_inputs = {}
        self._graph_rotary = {}
        self._continuation = CudaContinuation()

        self.cache_geometry = Qwen4CacheGeometry.from_config(config)
        torch.cuda.synchronize(self.device)
        free_memory, total_memory = torch.cuda.mem_get_info(self.device)
        reserved = 1 + graph_scratch_parent_count(self.cache_geometry.packings, max_batch_size)
        capacity = plan_cache_capacity(
            total_memory,
            free_memory,
            gpu_memory_utilization,
            self.cache_geometry.slab_bytes,
            reserved_parent_count=reserved,
            overhead_bytes=_CACHE_WORKSPACE_BYTES + _ACTIVATION_RESERVE_BYTES,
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
        # or the split-KV kernels of qsa_decode.py; prompt steps always take FlashInfer.
        self._qsa_split = qsa_decode_mode() == "split"
        self._qsa_split_rows = qsa_split_max_rows()
        self._qsa_pdl = decode_pdl()
        _LOG.info(
            "qwen4 QSA decode attention: %s (rows <= %s; PDL %s)",
            "split-KV" if self._qsa_split else "flashinfer",
            "any" if self._qsa_split_rows is None else self._qsa_split_rows,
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
        self._configure_cuda_graphs(
            {
                "decode": CudaGraphMode(
                    decode_graph_shapes,
                    self._new_decode_graph_step,
                    self._decode_graph_capture_inputs,
                ),
                # Prompt chunks run eagerly, but CudaRunner._check_cuda_graphs looks
                # up the "prefill" mode before every prompt step; it has no shapes,
                # so nothing is captured or replayed (Qwen3.5 with prompt graphs
                # disabled ends up with the same empty mode).
                "prefill": CudaGraphMode((), _no_prefill_graph, _no_prefill_graph),
            }
        )
        self.runner_config = RunnerConfig(
            max_batch_tokens=self.prefill_chunk_size,
            prefill_chunk_size=self.prefill_chunk_size,
            continuation_prefill=True,
            max_accepted_per_step=1,
            cache_layout=self.cache_layout,
        )

    # ------------------------------------------------------------------ helpers
    def _block_rotary(self, num_blocks: int) -> tuple[torch.Tensor, torch.Tensor]:
        starts = torch.arange(num_blocks, device=self.device) * self.qsa.block
        return self._model.language_model.rotary(starts, torch.bfloat16)

    def _sparse(self, cache, positions, num_blocks, *, graph=None, rotary=None):
        run = QsaSparseRun(
            cache,
            self.qsa,
            positions,
            num_blocks,
            eager_wrapper=None if graph is not None else self._qsa_eager,
            graph=graph,
        )
        return _Attention(
            sparse=run,
            rotary=self._block_rotary(num_blocks) if rotary is None else rotary,
            split=self._qsa_split,
            split_rows=self._qsa_split_rows,
            pdl=self._qsa_pdl,
        )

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

        if single:
            tokens = [packing.ends[row] - 1 for row in single]
            host = [position_of(row, token) for row, token in zip(single, tokens, strict=True)]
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
        sparse = None
        if parts:
            sparse = (long_tensor(sparse_tokens), QsaPromptRun(parts, self.qsa, self._qsa_eager))
        return _PackedAttention(prepared, dense_tokens, sparse)

    # ------------------------------------------------------------------ eager
    def _prefill(self, plan, rows, cache, token_ids, positions) -> ForwardOutput:
        """Every prompt row in one forward over the packed ``[1, T]`` tokens."""
        packing = PackedRows(rows, self.device)
        context_list = [int(context) for context in plan.context_lengths]
        if len(context_list) != packing.count:
            raise ValueError("Qwen4 prefill plan's context lengths disagree with its rows")
        contexts = torch.tensor(context_list, dtype=torch.long, device=self.device)
        recurrent, convolution, ple = self._initial_state(cache, contexts)
        attention = self._packed_attention(cache, packing, context_list, positions)
        hidden, recurrent, convolution, ple = self._model.language_model(
            token_ids[None],
            positions[None],
            cache=packed_cache(cache, packing.token_rows),
            attention=attention,
            recurrent_states=recurrent,
            convolution_states=convolution,
            ple_states=ple,
            packing=packing,
        )
        logits = self._model.logits(hidden[0].index_select(0, packing.last_tokens))
        scores = (
            prompt_scores(plan, hidden[0], self._model.logits)
            if plan.needs_prompt_logprobs
            else None
        )
        self._store_state(
            cache, positions.index_select(0, packing.last_tokens), recurrent, convolution, ple
        )
        sampled = self._sample(logits, plan)
        return format_output(logits, sampled, plan, prompt_logprobs=scores)

    def _decode_hidden(self, cache, token_ids, positions, attention):
        previous = (positions - 1).clamp_min(0)
        hidden, _, _, _ = self._model.language_model(
            token_ids[:, None],
            positions[:, None],
            cache=cache,
            attention=attention,
            recurrent_pool=cache.recurrent_pool(previous, positions),
        )
        return hidden[:, -1]

    def _ordinary_decode(self, plan, cache, anchors, positions) -> ForwardOutput:
        num_blocks = max(1, (int(positions.max()) + 1) // self.qsa.block)
        attention = self._sparse(cache, positions, num_blocks)
        logits = self._model.logits(self._decode_hidden(cache, anchors, positions, attention))
        return format_output(logits, self._sample(logits, plan), plan)

    def _eager_forward(self, plan, rows, cache, token_ids, positions):
        if plan.phase == BatchPhase.PREFILL:
            return self._prefill(plan, rows, cache, token_ids, positions)
        return self._ordinary_decode(plan, cache, token_ids, positions)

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

    def _graph_attention_for(self, shape: GraphShape):
        buffers = self._graph_attention.get(shape)
        if buffers is None:
            cache = self._graph_device_caches.get(shape)
            if cache is None:
                cache = self._cache.graph_cache(*shape)
                self._graph_device_caches[shape] = cache
            num_blocks = shape[1] // self.qsa.block
            workspace = torch.empty(_QSA_WORKSPACE_BYTES, dtype=torch.uint8, device=self.device)
            buffers = graph_buffers(shape[0], num_blocks, self.qsa, workspace)
            self._graph_attention[shape] = buffers
            self._graph_rotary[shape] = self._block_rotary(num_blocks)
        return buffers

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
        batch_size = plan.num_sequences
        history_pages = int(np.diff(cache_plan.groups[TARGET_GROUP].block_indptr).max())
        required_length = int(np.max(plan.positions)) + 1
        shape = self._select_cuda_graph(
            "decode",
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
        completion = self._enqueue_graph_output(
            plan, shape, inputs, feedback=feedback, asynchronous=enqueue
        )
        return completion if enqueue else completion.result()


__all__ = ["Qwen4CudaRunner"]
