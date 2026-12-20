"""Coalesced two-region-per-layer prefill CUDA graphs for DeepSeek-V4.1 Hopper.

Each transformer layer is captured as two coarse static-address regions around the
request-dependent eager attention/KV/indexer middle:
  1. ``prefill_pre_attn``:  HC_attn + qkv_projection + q_norm + wq_b (+ indexer weights_proj)
  2. ``prefill`` (post_attn): wo_a + wo_b + allreduce + HC_ffn + MoE (routed + shared + allreduce)

All buckets and layers share one ``[max_tokens, ...]`` ping-pong buffer pool (sliced to
``[:bucket]`` per shape), so static memory stays bounded while inter-region residual,
HC mix, FFN hidden, and inverse-RoPE attention outputs pass between regions with zero copy.
"""

from __future__ import annotations

import weakref
from collections.abc import Callable
from contextlib import nullcontext
from dataclasses import dataclass
from typing import Any, cast

import torch
from torch import Tensor

from resin.backend.collectives import layer_collectives
from resin.backend.cuda.graphs import CudaGraphMode, CudaGraphStep, GraphShape
from resin_models_cuda.deepseek_v41.attention import finish_output
from resin_models_cuda.deepseek_v41.hc import HCLazyPost


@dataclass(frozen=True, slots=True)
class _RegionSpec:
    name: str
    layer_id: int


def _prefill_buckets(max_tokens: int) -> tuple[int, ...]:
    """Coordinated prefill token buckets covering powers of two and intermediate widths."""
    buckets = {min(2**p, max_tokens) for p in range(max_tokens.bit_length() + 1)}
    buckets.update(
        min(step * i, max_tokens) for step in (32, 64, 128) for i in (5, 6, 7)
    )
    return tuple(sorted(buckets))


class PrefillBufferPool:
    """Single ``[max_tokens, ...]`` ping-pong buffer pool shared across buckets and layers.

    Region 1 (``pre_attn``) reads ``*_a`` (or ``res_b`` read-only for fresh layers) and
    writes ``*_b`` plus projection outputs. Region 2 (``post_attn``) reads ``*_b`` plus
    ``attn_out_buf``/``ids_buf`` and writes ``*_a``. Neither region mutates its inputs,
    so warmup, capture, and eager-vs-graph validation remain strictly side-effect free.
    """

    def __init__(
        self,
        *,
        device: torch.device,
        max_tokens: int,
        dim: int,
        hc_mult: int,
        head_dim: int,
        n_local_heads: int,
        n_local_groups: int,
        idx_local_heads: int,
        idx_head_dim: int,
        idx_w_dtype: torch.dtype = torch.bfloat16,
        has_compressor: bool,
        has_ep_valid_rows: bool,
        buckets: tuple[int, ...],
    ) -> None:
        self.device = device
        self.max_tokens = max_tokens
        self.dim = dim
        self.hc_mult = hc_mult
        self.head_dim = head_dim
        self.n_local_heads = n_local_heads
        self.n_local_groups = n_local_groups
        self.group_width = n_local_heads // n_local_groups * head_dim
        self.idx_local_heads = idx_local_heads
        self.idx_head_dim = idx_head_dim

        def alloc(*shape: int, dtype: torch.dtype = torch.bfloat16) -> Tensor:
            return torch.zeros((max_tokens, *shape), dtype=dtype, device=device)

        self.hidden_a = alloc(dim)
        self.res_a = alloc(hc_mult, dim)
        self.res_b = alloc(hc_mult, dim)
        self.pre_a = alloc(hc_mult, dtype=torch.float32)
        self.post_a = alloc(hc_mult, dtype=torch.float32)
        self.comb_a = alloc(hc_mult, hc_mult, dtype=torch.float32)
        self.pre_b = alloc(hc_mult, dtype=torch.float32)
        self.post_b = alloc(hc_mult, dtype=torch.float32)
        self.comb_b = alloc(hc_mult, hc_mult, dtype=torch.float32)
        self.kv_buf = alloc(head_dim)
        self.q_buf = alloc(n_local_heads * head_dim)
        self.idx_q_buf = alloc(idx_local_heads * idx_head_dim) if idx_local_heads else None
        self.idx_w_buf = alloc(idx_local_heads, dtype=idx_w_dtype) if idx_local_heads else None
        self.val_buf = alloc(dim) if has_compressor else None
        self.attn_out_buf = alloc(n_local_groups, self.group_width)
        self.ids_buf = alloc(dtype=torch.int64)

        self.ep_valid_rows: dict[int, Tensor] = (
            {b: torch.tensor(b, dtype=torch.int32, device=device) for b in buckets}
            if has_ep_valid_rows
            else {}
        )
        self._ep_valid_val: dict[int, int] = {b: b for b in self.ep_valid_rows}
        # Maps base buffer data_ptr -> largest bucket whose [tokens:bucket] tail is guaranteed
        # to hold finite values written by a preceding region at that bucket.
        self._valid_bucket: dict[int, int] = {}
        self._ids_ref: tuple[weakref.ref[Tensor], int, int, int, int] | None = None

    def stage(self, target: Tensor, value: Tensor, tokens: int, bucket: int, *, track_tail: bool = True) -> None:
        """Copy ``value`` into ``target[:tokens]`` (skipping copy when already resident) and zero tail."""
        ptr = target.data_ptr()
        if value.data_ptr() == ptr and value.is_contiguous():
            if tokens < bucket and (not track_tail or self._valid_bucket.get(ptr, 0) < bucket):
                target[tokens:bucket].zero_()
                if track_tail:
                    self._valid_bucket[ptr] = bucket
            return
        if tokens == bucket:
            target.copy_(value)
        else:
            target[:tokens].copy_(value)
            target[tokens:bucket].zero_()
        if track_tail:
            self._valid_bucket[ptr] = bucket

    def stage_ids(self, ids: Tensor, tokens: int, bucket: int) -> None:
        """Copy token ids into ``ids_buf`` once per distinct live non-inference tensor/shape."""
        flat = ids.reshape(-1)
        is_inf = ids.is_inference()
        if not is_inf and self._ids_ref is not None:
            ref, ptr, ver, prev_tok, prev_b = self._ids_ref
            if (
                ref() is ids
                and ids.data_ptr() == ptr
                and ids._version == ver
                and prev_tok == tokens
                and prev_b == bucket
            ):
                return
        target = self.ids_buf[:bucket]
        if tokens == bucket:
            target.copy_(flat)
        else:
            target[:tokens].copy_(flat)
            target[tokens:bucket].zero_()
        if is_inf:
            self._ids_ref = None
        else:
            self._ids_ref = (weakref.ref(ids), ids.data_ptr(), ids._version, tokens, bucket)

    def set_valid_rows(self, bucket: int, tokens: int) -> None:
        scalar = self.ep_valid_rows.get(bucket)
        if scalar is not None and self._ep_valid_val.get(bucket) != tokens:
            scalar.fill_(tokens)
            self._ep_valid_val[bucket] = tokens

    def mark_written(self, *tensors: Tensor, bucket: int) -> None:
        for tensor in tensors:
            self._valid_bucket[tensor.data_ptr()] = bucket

    def clear(self) -> None:
        self.ep_valid_rows.clear()
        self._ep_valid_val.clear()
        self._valid_bucket.clear()
        self._ids_ref = None
        for name in (
            "hidden_a", "res_a", "res_b", "pre_a", "post_a", "comb_a",
            "pre_b", "post_b", "comb_b", "kv_buf", "q_buf", "idx_q_buf",
            "idx_w_buf", "val_buf", "attn_out_buf", "ids_buf",
        ):
            setattr(self, name, None)


class CoalescedPreAttnGraphs:
    """Coalesced Region 1: HC_attn + project + query (+ indexer weights_proj)."""

    def __init__(
        self,
        runner,
        layers: tuple[Any, ...],
        pool: PrefillBufferPool,
        buckets: tuple[int, ...],
        *,
        fresh_flags: tuple[bool, ...],
        capture_context: Callable = nullcontext,
        mode: str = "prefill_pre_attn",
    ) -> None:
        self.runner = runner
        self.layers = layers
        self.pool = pool
        self.buckets = buckets
        self.fresh_flags = fresh_flags
        self.capture_context = capture_context
        self.mode = mode
        self.coordinated = False
        self.regions = tuple(_RegionSpec(f"layer.{layer.layer_id}.pre_attn", layer.layer_id) for layer in layers)
        self._step_inputs: dict[tuple[int, int], dict[str, Tensor]] = {}
        self.buffers: dict[Any, Any] = {"_step_inputs": self._step_inputs}
        runner._require_cuda_graph_executor().add_mode(
            mode,
            CudaGraphMode(
                tuple((n, i + 1) for i in range(len(layers)) for n in buckets),
                self.build,
                self._capture_inputs,
            ),
        )

    def _io(self, bucket: int, region_idx: int) -> tuple[dict[str, Tensor], tuple[Tensor, ...]]:
        layer = self.layers[region_idx]
        fresh = self.fresh_flags[region_idx]
        p = self.pool
        if fresh:
            inputs = {
                "res": p.res_b[:bucket],
                "pre": p.pre_a[:bucket],
            }
        else:
            inputs = {
                "hidden": p.hidden_a[:bucket],
                "res": p.res_a[:bucket],
                "pre": p.pre_a[:bucket],
                "post": p.post_a[:bucket],
                "comb": p.comb_a[:bucket],
            }
        outputs: list[Tensor] = [
            p.res_b[:bucket],
            p.pre_b[:bucket],
            p.post_b[:bucket],
            p.comb_b[:bucket],
            p.kv_buf[:bucket],
            p.q_buf[:bucket],
        ]
        if hasattr(layer.attn, "indexer"):
            assert p.idx_q_buf is not None and p.idx_w_buf is not None
            outputs.extend((p.idx_q_buf[:bucket], p.idx_w_buf[:bucket]))
        if hasattr(layer.attn, "compressor"):
            assert p.val_buf is not None
            outputs.append(p.val_buf[:bucket])
        return inputs, tuple(outputs)

    def _capture_inputs(self, shape: GraphShape) -> dict[str, Tensor]:
        key = (shape[0], shape[1] - 1)
        if key not in self._step_inputs:
            self._step_inputs[key] = self._io(*key)[0]
        return self._step_inputs[key]

    def build(self, shape: GraphShape) -> CudaGraphStep:
        bucket, region_idx = shape[0], shape[1] - 1
        layer = self.layers[region_idx]
        fresh = self.fresh_flags[region_idx]
        inputs, outputs = self._io(bucket, region_idx)
        self._step_inputs[(bucket, region_idx)] = inputs

        res_out, pre_out, post_out, comb_out, kv_out, q_out = outputs[:6]
        cursor = 6
        has_indexer = hasattr(layer.attn, "indexer")
        idx_q_out = idx_w_out = None
        if has_indexer:
            idx_q_out, idx_w_out = outputs[cursor], outputs[cursor + 1]
            cursor += 2
        has_compressor = hasattr(layer.attn, "compressor")
        val_out = outputs[cursor] if has_compressor else None

        def launch() -> None:
            with self.capture_context():
                if fresh:
                    value, _, _, _, _ = layer._fused_transition(
                        None,
                        inputs["res"],
                        None,
                        None,
                        inputs["pre"],
                        "attn",
                        out_val=val_out,
                        out_pre=pre_out,
                        out_post=post_out,
                        out_comb=comb_out,
                    )
                else:
                    value, _, _, _, _ = layer._fused_transition(
                        inputs["hidden"],
                        inputs["res"],
                        inputs["post"],
                        inputs["comb"],
                        inputs["pre"],
                        "attn",
                        out_val=val_out,
                        out_res=res_out,
                        out_pre=pre_out,
                        out_post=post_out,
                        out_comb=comb_out,
                    )
                qr, kv = layer.attn._project(value[None])
                qr, kv = qr.squeeze(0), kv.squeeze(0)
                kv_out.copy_(kv)
                main_q, index_q = layer.attn.project_query(qr)
                q_out.copy_(main_q)
                if has_indexer:
                    assert idx_q_out is not None and idx_w_out is not None and index_q is not None
                    idx_q_out.copy_(index_q)
                    idx_w_out.copy_(layer.attn.indexer.weights_proj(value))

        return CudaGraphStep(inputs, outputs, launch)

    def _run_eager(self, region_idx: int, hidden: Tensor, pre: Any):
        layer = self.layers[region_idx]
        if isinstance(pre, HCLazyPost):
            value, res, attn_pre, post, comb = layer._fused_transition(
                hidden, pre.residual, pre.post, pre.comb, pre.pre, "attn"
            )
        else:
            value, res, attn_pre, post, comb = layer._fused_transition(
                None, hidden, None, None, pre, "attn"
            )
        qr, kv = layer.attn._project(value)
        main_q, index_q = layer.attn.project_query(qr)
        idx_w = layer.attn.indexer.weights_proj(value) if hasattr(layer.attn, "indexer") else None
        val_keep = value if hasattr(layer.attn, "compressor") else None
        return res, attn_pre, post, comb, kv, main_q, index_q, idx_w, val_keep

    def invoke(self, region_idx: int, hidden: Tensor, pre: Any):
        """Run Region 1 on ``[1, T, ...]`` inputs; returns ``[1, T, ...]`` tensors."""
        fresh = self.fresh_flags[region_idx]
        if not self.runner._prefill_graph_active or isinstance(pre, HCLazyPost) == fresh:
            return self._run_eager(region_idx, hidden, pre)
        tokens = hidden.shape[1]
        if not tokens:
            return self._run_eager(region_idx, hidden, pre)
        bucket = next((n for n in self.buckets if n >= tokens), None)
        if bucket is None:
            self.runner._cuda_graph_fallback(self.mode, "tokens_or_layout")
            return self._run_eager(region_idx, hidden, pre)

        inputs = self._capture_inputs((bucket, region_idx + 1))
        p = self.pool
        if fresh:
            p.stage(inputs["res"], hidden.squeeze(0), tokens, bucket)
            p.stage(inputs["pre"], pre.squeeze(0), tokens, bucket)
        else:
            assert isinstance(pre, HCLazyPost)
            p.stage(inputs["hidden"], hidden.squeeze(0), tokens, bucket)
            p.stage(inputs["res"], pre.residual.squeeze(0), tokens, bucket)
            p.stage(inputs["pre"], pre.pre.squeeze(0), tokens, bucket)
            p.stage(inputs["post"], pre.post.squeeze(0), tokens, bucket)
            p.stage(inputs["comb"], pre.comb.squeeze(0), tokens, bucket)

        outputs = cast(
            tuple[Tensor, ...],
            self.runner._run_cuda_graph(self.mode, (bucket, region_idx + 1), inputs),
        )
        p.mark_written(outputs[0], outputs[1], outputs[2], outputs[3], bucket=bucket)

        layer = self.layers[region_idx]
        res, attn_pre, post, comb, kv, main_q = (t[:tokens][None] for t in outputs[:6])
        cursor = 6
        index_q = idx_w = None
        if hasattr(layer.attn, "indexer"):
            index_q = outputs[cursor][:tokens][None]
            idx_w = outputs[cursor + 1][:tokens][None]
            cursor += 2
        val_keep = outputs[cursor][:tokens][None] if hasattr(layer.attn, "compressor") else None
        return res, attn_pre, post, comb, kv, main_q, index_q, idx_w, val_keep

    def clear(self) -> None:
        self._step_inputs.clear()
        self.buffers.clear()

    @property
    def callbacks(self) -> tuple[Callable[..., Any], ...]:
        return tuple(
            lambda hidden, pre, region_idx=i: self.invoke(region_idx, hidden, pre)
            for i in range(len(self.layers))
        )


class CoalescedPostAttnGraphs:
    """Coalesced Region 2 (mode ``prefill``): finish + HC_ffn + prefill_ffn."""

    def __init__(
        self,
        runner,
        layers: tuple[Any, ...],
        pool: PrefillBufferPool,
        buckets: tuple[int, ...],
        *,
        pad_up_to: int,
        capture_context: Callable = nullcontext,
        mode: str = "prefill",
    ) -> None:
        self.runner = runner
        self.layers = layers
        self.pool = pool
        self.buckets = buckets
        self.pad_up_to = pad_up_to
        self.capture_context = capture_context
        self.mode = mode
        self.coordinated = True
        self.regions = tuple(_RegionSpec(f"layer.{layer.layer_id}.post_attn", layer.layer_id) for layer in layers)
        self._step_inputs: dict[tuple[int, int], dict[str, Tensor]] = {}
        self.buffers: dict[Any, Any] = {"_step_inputs": self._step_inputs}
        runner._require_cuda_graph_executor().add_mode(
            mode,
            CudaGraphMode(
                tuple((n, i + 1) for i in range(len(layers)) for n in buckets),
                self.build,
                self._capture_inputs,
            ),
        )

    def _io(self, bucket: int) -> tuple[dict[str, Tensor], tuple[Tensor, ...]]:
        p = self.pool
        inputs: dict[str, Tensor] = {
            "attn_out": p.attn_out_buf[:bucket],
            "res": p.res_b[:bucket],
            "pre": p.pre_b[:bucket],
            "post": p.post_b[:bucket],
            "comb": p.comb_b[:bucket],
            "ids": p.ids_buf[:bucket],
        }
        if bucket in p.ep_valid_rows:
            inputs["ep_valid_rows"] = p.ep_valid_rows[bucket]
        outputs = (
            p.hidden_a[:bucket],
            p.res_a[:bucket],
            p.pre_a[:bucket],
            p.post_a[:bucket],
            p.comb_a[:bucket],
        )
        return inputs, outputs

    def _capture_inputs(self, shape: GraphShape) -> dict[str, Tensor]:
        key = (shape[0], shape[1] - 1)
        if key not in self._step_inputs:
            self._step_inputs[key] = self._io(shape[0])[0]
        return self._step_inputs[key]

    def build(self, shape: GraphShape) -> CudaGraphStep:
        bucket, region_idx = shape[0], shape[1] - 1
        layer = self.layers[region_idx]
        inputs, outputs = self._io(bucket)
        self._step_inputs[(bucket, region_idx)] = inputs
        hidden_out, res_out, pre_out, post_out, comb_out = outputs

        def launch() -> None:
            with (
                self.runner._parallel_graph_capacity(
                    bucket, valid_rows=inputs.get("ep_valid_rows")
                ),
                self.capture_context(),
            ):
                attn_hidden = finish_output(layer.attn, (inputs["attn_out"],))
                ffn_in, _, _, _, _ = layer._fused_transition(
                    attn_hidden,
                    inputs["res"],
                    inputs["post"],
                    inputs["comb"],
                    inputs["pre"],
                    "ffn",
                    out_res=res_out,
                    out_pre=pre_out,
                    out_post=post_out,
                    out_comb=comb_out,
                )
                ffn_out = layer.ffn(ffn_in, inputs["ids"])
                hidden_out.copy_(ffn_out)

        return CudaGraphStep(inputs, outputs, launch)

    def _run_eager(self, region_idx: int, attn_out: Tensor, res: Tensor, attn_pre: Tensor, post: Tensor, comb: Tensor, ids: Tensor):
        layer = self.layers[region_idx]
        attn_hidden = finish_output(layer.attn, (attn_out,)).reshape(1, -1, layer.args.dim)
        ffn_in, next_res, ffn_pre, ffn_post, ffn_comb = layer._fused_transition(
            attn_hidden, res, post, comb, attn_pre, "ffn"
        )
        ffn_out = layer.ffn(ffn_in, ids)
        return ffn_out, HCLazyPost(next_res, ffn_pre, ffn_post, ffn_comb)

    def invoke(
        self,
        region_idx: int,
        attn_out: Tensor,
        res: Tensor,
        attn_pre: Tensor,
        post: Tensor,
        comb: Tensor,
        ids: Tensor,
    ) -> tuple[Tensor, HCLazyPost]:
        """Run Region 2 on ``attn_out [T, groups, width]`` and ``[1, T, ...]`` HC state."""
        if not self.runner._prefill_graph_active:
            return self._run_eager(region_idx, attn_out, res, attn_pre, post, comb, ids)
        tokens = attn_out.shape[0]
        distributed = getattr(self.runner, "_distributed_prefill_scope", False)
        bucket = (
            self.runner._distributed_prefill_region_buckets.get(
                region_idx, self.runner._distributed_prefill_bucket
            )
            if distributed
            else next((n for n in self.buckets if n >= tokens), None)
        )
        if distributed and bucket is not None and tokens > bucket:
            raise ValueError("prefill region exceeds its agreed graph token capacity")
        reason = None
        if bucket is None:
            reason = "tokens_or_layout"
        elif not distributed and tokens > self.pad_up_to and tokens != bucket:
            reason = "padding"
        if reason is not None:
            self.runner._cuda_graph_fallback(self.mode, reason)
            return self._run_eager(region_idx, attn_out, res, attn_pre, post, comb, ids)

        bucket_i = cast(int, bucket)
        inputs = self._capture_inputs((bucket_i, region_idx + 1))
        p = self.pool
        p.set_valid_rows(bucket_i, tokens)
        # attn_out may already reside in attn_out_buf[:tokens] via rope_rows(out=...); always zero tail if padded.
        p.stage(inputs["attn_out"], attn_out, tokens, bucket_i, track_tail=False)
        p.stage(inputs["res"], res.squeeze(0), tokens, bucket_i)
        p.stage(inputs["pre"], attn_pre.squeeze(0), tokens, bucket_i)
        p.stage(inputs["post"], post.squeeze(0), tokens, bucket_i)
        p.stage(inputs["comb"], comb.squeeze(0), tokens, bucket_i)
        p.stage_ids(ids, tokens, bucket_i)

        outputs = cast(
            tuple[Tensor, ...],
            self.runner._run_cuda_graph(self.mode, (bucket_i, region_idx + 1), inputs),
        )
        p.mark_written(*outputs, bucket=bucket_i)
        ffn_out, next_res, ffn_pre, ffn_post, ffn_comb = (t[:tokens][None] for t in outputs)
        return ffn_out, HCLazyPost(next_res, ffn_pre, ffn_post, ffn_comb)

    def invoke_empty(self, region_idx: int, hidden: Tensor, ids: Tensor) -> Tensor:
        """Empty prefill join (0 local tokens) for DP replicas that finish fewer prefill rows."""
        layer = self.layers[region_idx]
        if hidden.shape[0] != 0 or not self.runner._prefill_graph_active:
            return layer.ffn(hidden, ids)
        distributed = getattr(self.runner, "_distributed_prefill_scope", False)
        bucket = (
            self.runner._distributed_prefill_region_buckets.get(
                region_idx, self.runner._distributed_prefill_bucket
            )
            if distributed
            else (self.buckets[0] if self.buckets else None)
        )
        if bucket is None:
            self.runner._cuda_graph_fallback(self.mode, "tokens_or_layout")
            return layer.ffn(hidden, ids)
        inputs = self._capture_inputs((bucket, region_idx + 1))
        self.pool.set_valid_rows(bucket, 0)
        outputs = cast(
            tuple[Tensor, ...],
            self.runner._run_cuda_graph(self.mode, (bucket, region_idx + 1), inputs),
        )
        return outputs[0][:0]

    def clear(self) -> None:
        self._step_inputs.clear()
        self.buffers.clear()

    @property
    def callbacks(self) -> tuple[Callable[..., tuple[Tensor, HCLazyPost]], ...]:
        return tuple(
            lambda attn_out, res, attn_pre, post, comb, ids, region_idx=i: self.invoke(
                region_idx, attn_out, res, attn_pre, post, comb, ids
            )
            for i in range(len(self.layers))
        )

    @property
    def empty_callbacks(self) -> tuple[Callable[[Tensor, Tensor | None], Tensor], ...]:
        return tuple(
            lambda hidden, ids=None, region_idx=i: self.invoke_empty(
                region_idx, hidden, ids if ids is not None else self.pool.ids_buf[:0]
            )
            for i in range(len(self.layers))
        )


def configure_coalesced_prefill_graphs(
    runner,
    model,
    *,
    max_tokens: int,
    capture_context: Callable = nullcontext,
) -> tuple[PrefillBufferPool, CoalescedPreAttnGraphs, CoalescedPostAttnGraphs]:
    """Register coalesced prefill graph modes and bind callbacks onto ``model.layers``."""
    layers = tuple(model.layers)
    first_attn = layers[0].attn
    indexer = next((layer.attn.indexer for layer in layers if hasattr(layer.attn, "indexer")), None)
    has_compressor = any(hasattr(layer.attn, "compressor") for layer in layers)
    has_ep_valid = bool(
        getattr(runner, "_parallel_graph_groups", None) is not None
        and any(layer_collectives(runner._parallel_graph_model))
    )
    buckets = _prefill_buckets(max_tokens) if runner.cuda_graph_prefill == "breakable" else ()
    pool = PrefillBufferPool(
        device=runner.device,
        max_tokens=max_tokens,
        dim=model.args.dim,
        hc_mult=model.hc_mult,
        head_dim=first_attn.head_dim,
        n_local_heads=first_attn.n_local_heads,
        n_local_groups=first_attn.n_local_groups,
        idx_local_heads=indexer.local_heads if indexer is not None else 0,
        idx_head_dim=indexer.head_dim if indexer is not None else 0,
        idx_w_dtype=getattr(indexer.weights_proj, "output_dtype", torch.bfloat16) if indexer is not None else torch.bfloat16,
        has_compressor=has_compressor,
        has_ep_valid_rows=has_ep_valid,
        buckets=buckets,
    )
    fresh_flags = tuple(
        layer.layer_id == 0
        or layer.engram is not None
        or layer.layer_id in model.target_layer_ids
        for layer in layers
    )
    # Keep CudaRunner's prefill operation count aligned with layer count for distributed range checks.
    runner._prefill_operations = tuple(layer.ffn for layer in layers)
    runner._prefill_hidden_size = model.args.dim
    runner._prefill_token_ids = True

    pre_graphs = CoalescedPreAttnGraphs(
        runner,
        layers,
        pool,
        buckets,
        fresh_flags=fresh_flags,
        capture_context=capture_context,
        mode="prefill_pre_attn",
    )
    post_graphs = CoalescedPostAttnGraphs(
        runner,
        layers,
        pool,
        buckets,
        pad_up_to=max_tokens,
        capture_context=capture_context,
        mode="prefill",
    )
    if not hasattr(runner, "_prefill_tensor_graphs"):
        runner._prefill_tensor_graphs = {}
    runner._prefill_tensor_graphs["prefill_pre_attn"] = pre_graphs
    runner._prefill_tensor_graphs["prefill"] = post_graphs
    # Make close_cuda_graphs() release the shared pool via post_graphs.buffers.
    post_graphs.buffers["pool"] = pool

    for layer, pre_cb, post_cb, empty_cb in zip(
        layers, pre_graphs.callbacks, post_graphs.callbacks, post_graphs.empty_callbacks, strict=True
    ):
        layer.prefill_pre_attn = pre_cb
        layer.prefill_post_attn = post_cb
        layer.prefill_ffn = empty_cb
    model._prefill_attn_out_buf = pool.attn_out_buf
    return pool, pre_graphs, post_graphs
