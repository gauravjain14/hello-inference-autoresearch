"""Breakable prompt CUDA graphs for Qwen4: one captured region per decoder layer.

A prompt forward (``Qwen4TextModel._prefill_fused``) alternates eager attention (GDN or
QSA/FlashInfer, which read per-request metadata and state) with
``Qwen4TextModel.prefill_layer_region``: the MoE hyper-connection, the MoE and, unless
the next layer has a PLE or this is the last layer, the next attention hyper-connection.
That region is row-wise and reads nothing on the host, so this module captures it once
per (row bucket, layer) and replays it on the forward's rows padded with zero rows.

Buffers: every bucket's graph reads and writes leading-row views of one set of
``max_tokens``-row buffers (graphs never run at once). The hyper state lives in two
buffers; layer ``i``'s graph reads buffer ``i % 2`` and writes the other one directly
(``hyper_out``), so the 128 MiB state (8192 rows) chains from one region into the next
without a copy: ``run`` skips the copy of any argument that already is its buffer's
view. Other arguments are copied in and their padding rows zeroed. Zero padding rows
stay zero through every region (zero hyper, attention output and logits give a zero
norm, mix, MoE output and inject), so padding never reaches valid rows' values;
row-independent kernels mean valid rows equal an eager run at the bucket's row count.
"""

from __future__ import annotations

import os
from typing import TYPE_CHECKING

import torch
from torch import Tensor

from resin.backend.cuda.graphs import CudaGraphMode, CudaGraphStep, GraphShape

if TYPE_CHECKING:
    from resin_models_cuda.qwen4.model import Qwen4TextModel

MODE = "prefill"
POLICY_ENV = "RESIN_QWEN4_PREFILL_GRAPH"
POLICIES = ("disabled", "breakable")
# Below this many rows every power of two is a bucket; above it, BUCKETS_PER_OCTAVE evenly
# spaced buckets per octave bound the padding at 1/16 of the rows (a 2048-token prompt with
# 15 decode rows replays the 2176-row graphs).
DENSE_FROM = 1024
BUCKETS_PER_OCTAVE = 16


def policy_from_env() -> str:
    """The Qwen4 prompt graph policy, ``RESIN_QWEN4_PREFILL_GRAPH``: "breakable" captures the layer
    regions (it needs RESIN_QWEN4_HC_PREFILL=fused); unset or "disabled" runs prompts eagerly. Opt-in
    until a gate makes it the default; any other value is an error."""
    value = os.environ.get(POLICY_ENV, "disabled")
    if value not in POLICIES:
        raise ValueError(f"{POLICY_ENV}={value!r}; expected one of {POLICIES}")
    return value


def prefill_buckets(max_tokens: int) -> tuple[int, ...]:
    """Row buckets for prompt regions of at most ``max_tokens`` rows (always a bucket)."""
    if type(max_tokens) is not int or max_tokens <= 0:
        raise ValueError("max_tokens must be a positive integer")
    buckets = {max_tokens}
    size = 1
    while size < min(max_tokens, DENSE_FROM):
        buckets.add(size)
        size *= 2
    octave = DENSE_FROM
    while octave < max_tokens:
        buckets.update(range(octave, min(2 * octave, max_tokens), octave // BUCKETS_PER_OCTAVE))
        octave *= 2
    return tuple(sorted(buckets))


def region_buffer_bytes(config, max_tokens: int) -> int:
    """Device bytes of ``PrefillLayerGraphs``'s static buffers (two hyper states, the attention output
    and next-block input, two logits)."""
    columns = 2 * config.hc_hidden_size + 2 * config.hidden_size + 2 * config.hc_count
    return max_tokens * columns * torch.bfloat16.itemsize


_NEGATIVE_RESERVE_TOLERANCE_BYTES = 64 * 1024**2


def activation_reserve_use(
    free_at_plan: int, free_after_capture: int, planned_bytes: int, reserve_bytes: int
) -> int:
    """Device bytes the graph captures (and everything else allocated after the cache plan
    besides the planned ``planned_bytes``: KV pool, workspace, region buffers) took out of
    the activation reserve; more than ``reserve_bytes`` is an error, since the KV pool was
    sized on the assumption that it fits. A large negative value indicates stale
    caching-allocator segments distorted ``free_at_plan`` and is also rejected."""
    used = free_at_plan - free_after_capture - planned_bytes
    if used < -_NEGATIVE_RESERVE_TOLERANCE_BYTES:
        raise RuntimeError(
            f"CUDA graph capture memory accounting is negative ({used / 1024**3:.2f} GiB); "
            "release caching-allocator segments with torch.cuda.empty_cache() before "
            "measuring free_at_plan and free_after"
        )
    if used > reserve_bytes:
        raise RuntimeError(
            f"CUDA graph capture took {used / 1024**3:.2f} GiB beyond the planned allocations; "
            f"the activation reserve is {reserve_bytes / 1024**3:.2f} GiB (lower the prompt chunk "
            "or raise the reserve)"
        )
    return used


class PrefillLayerGraphs:
    """The ``prefill`` graph mode of a Qwen4 runner: shapes (bucket, layer + 1).

    With ``cuda_graph_prefill="disabled"`` the mode has no shapes and ``run`` is the eager
    region. Results of ``run`` are views of shared buffers, valid until the next ``run``.
    ``dtype`` is the buffers' (the engine's BF16; CPU tests run FP32).
    """

    def __init__(
        self, runner, model: Qwen4TextModel, *, max_tokens: int, dtype: torch.dtype = torch.bfloat16
    ) -> None:
        self.runner, self.model = runner, model
        self.layers = len(model.layers)
        self.buckets = prefill_buckets(max_tokens) if runner.cuda_graph_prefill == "breakable" else ()
        if self.buckets and model.hc_prefill != "fused":
            raise ValueError(
                "Qwen4 prompt graphs capture the fused hyper-connections: breakable prefill needs "
                "RESIN_QWEN4_HC_PREFILL=fused"
            )
        config = model.config
        rows = max(self.buckets, default=0)

        def buffer(columns: int) -> Tensor:
            return torch.zeros((rows, columns), dtype=dtype, device=runner.device)

        self._hyper = (buffer(config.hc_hidden_size), buffer(config.hc_hidden_size))
        self._attention_output = buffer(config.hidden_size)
        self._attention_logits = buffer(config.hc_count)
        self._block = buffer(config.hidden_size)
        self._logits = buffer(config.hc_count)
        self._inputs: dict[GraphShape, dict[str, Tensor]] = {}
        runner._require_cuda_graph_executor().add_mode(
            MODE,
            CudaGraphMode(
                tuple((bucket, layer + 1) for layer in range(self.layers) for bucket in self.buckets),
                self._build,
                self._capture_inputs,
            ),
        )

    def _shape_inputs(self, shape: GraphShape) -> dict[str, Tensor]:
        """The one mapping of a shape's input views: replays pass this object, so nothing is staged."""
        inputs = self._inputs.get(shape)
        if inputs is None:
            bucket, region = shape
            inputs = {
                "hyper": self._hyper[(region - 1) % 2][:bucket],
                "attention_output": self._attention_output[:bucket],
                "attention_logits": self._attention_logits[:bucket],
            }
            self._inputs[shape] = inputs
        return inputs

    def _capture_inputs(self, shape: GraphShape) -> dict[str, Tensor]:
        inputs = self._shape_inputs(shape)
        for value in inputs.values():
            value.zero_()
        return inputs

    def _build(self, shape: GraphShape) -> CudaGraphStep:
        bucket, region = shape
        inputs = self._shape_inputs(shape)
        hyper_out = self._hyper[region % 2][:bucket]
        output = (hyper_out, self._block[:bucket], self._logits[:bucket])
        layer = region - 1

        def launch() -> None:
            hyper, block, logits = self.model.prefill_layer_region(
                layer,
                inputs["hyper"],
                inputs["attention_output"],
                inputs["attention_logits"],
                hyper_out=hyper_out,
            )
            if hyper.data_ptr() != hyper_out.data_ptr():
                raise RuntimeError("the prompt region did not write its hyper state into its output buffer")
            output[1].copy_(block)
            output[2].copy_(logits)

        return CudaGraphStep(inputs, output, launch)

    def run(
        self, layer: int, hyper: Tensor, attention_output: Tensor, attention_logits: Tensor
    ) -> tuple[Tensor, Tensor, Tensor]:
        """``prefill_layer_region(layer, ...)``, replayed from the smallest bucket holding the rows
        while the runner's prompt graphs are active (``CudaRunner._prefill_graphs``)."""
        if not self.runner._prefill_graph_active:
            return self.model.prefill_layer_region(layer, hyper, attention_output, attention_logits)
        tokens = hyper.shape[0]
        bucket = next((size for size in self.buckets if size >= tokens), None)
        if bucket is None:
            self.runner._cuda_graph_fallback(MODE, "tokens")
            return self.model.prefill_layer_region(layer, hyper, attention_output, attention_logits)
        shape = (bucket, layer + 1)
        inputs = self._shape_inputs(shape)
        for name, value in (
            ("hyper", hyper),
            ("attention_output", attention_output),
            ("attention_logits", attention_logits),
        ):
            target = inputs[name]
            if value.shape != (tokens, target.shape[1]) or value.dtype != target.dtype:
                raise ValueError(
                    f"prompt region input {name} has shape {tuple(value.shape)} and dtype {value.dtype}; "
                    f"expected ({tokens}, {target.shape[1]}) {target.dtype}"
                )
            if value.data_ptr() == target.data_ptr() and value.stride() == target.stride():
                # The previous region's output: already in place, its padding rows still zero.
                continue
            target[:tokens].copy_(value)
            target[tokens:].zero_()
        output = self.runner._run_cuda_graph(MODE, shape, inputs)
        return tuple(value[:tokens] for value in output)


__all__ = [
    "BUCKETS_PER_OCTAVE",
    "DENSE_FROM",
    "MODE",
    "POLICIES",
    "POLICY_ENV",
    "PrefillLayerGraphs",
    "activation_reserve_use",
    "policy_from_env",
    "prefill_buckets",
    "region_buffer_bytes",
]
