"""Qwen4 QSA (query-selected block-sparse) attention over Resin's paged KV.

Reference semantics (``Qwen4ExpTextQSAIndexer``): for a query at position p the
visible tokens 0..p form ``nb = (p + 1) // 4`` complete 4-token blocks and a tail of
``(p + 1) % 4`` tokens. Each block's key is the FP32 mean of its four raw index keys
(rounded to BF16), RMS-normalized, then rotated at the block's first position. The
block score is ``sum_h relu(q_h . k_block) / sqrt(d)``; the top ``budget / 4`` blocks
plus the tail are attended. With ``nb <= budget / 4`` every visible token is kept, so
the result is ordinary causal attention.

Stand-in: the selected blocks become 4-token pages of the same KV arena (a 128-token
page is 64 consecutive 4-token pages, keys and values at their usual offsets), and
FlashInfer's FA2 paged decode kernel (tensor-core GQA path, no split-KV) attends one
query per "request" over its own page list. Block scoring and top-k are torch.
Prompt chunks whose queries all keep every block use FlashInfer's dense causal
paged prefill instead (identical math).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor

from resin_models_cuda.qwen4.cache import Qwen4DeviceCache
from resin_models_cuda.qwen4.indexing import (
    QsaGeometry,
    place_part_pages,
    select_blocks,
    sparse_pages,
    stack_page_lists,
    verify_rows,
)
from resin_models_cuda.qwen4.qsa_decode import qsa_decode, unit_rows
from resin_models_cuda.qwen4.qsa_prefill import qsa_prefill, qsa_select_blocks_fused
from resin_models_cuda.qwen4.qsa_scores import block_scores, index_page_rows, select_from_scores


def sigmoid_gate(output: Tensor, gate: Tensor) -> Tensor:
    """The attention output [B, T, H, D] times ``sigmoid(gate)``, flattened to [B, T, H * D] (BF16 ops)."""
    batch, tokens = output.shape[:2]
    return output.reshape(batch, tokens, -1) * torch.sigmoid(gate.reshape(batch, tokens, -1))


def rotate_half(x: Tensor) -> Tensor:
    first, second = x.chunk(2, dim=-1)
    return torch.cat((-second, first), dim=-1)


def apply_partial_rotary(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    """Rotate the leading ``cos.shape[-1]`` features (NeoX halves), keep the rest.

    ``cos``/``sin`` broadcast against ``x[..., :rotary]`` (BF16 math, as the reference).
    """
    rotary = cos.shape[-1]
    head, rest = x[..., :rotary], x[..., rotary:]
    return torch.cat((head * cos + rotate_half(head) * sin, rest), dim=-1)


def rms_norm_one_centered(x: Tensor, weight: Tensor, eps: float) -> Tensor:
    normalized = x.float() * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + eps)
    return (normalized * (1.0 + weight.float())).to(x.dtype)


def block_keys(
    cache: Qwen4DeviceCache,
    layer: int,
    num_blocks: int,
    norm_weight: Tensor,
    eps: float,
    cos: Tensor,
    sin: Tensor,
    block: int,
    *,
    group: int = 0,
    shift: int = 0,
) -> Tensor:
    """[R, num_blocks, d] BF16 pooled, normalized, rotated block keys per cache row.

    ``cos``/``sin`` are [num_blocks, rotary] at the blocks' first positions. Blocks a
    row has not completed read whatever its page table points at; callers mask them.
    """
    rows = cache.groups[group].slab_ids.shape[0]
    positions = (torch.arange(num_blocks * block, device=cos.device) + shift).expand(rows, -1)
    if group == 0:
        raw = cache.index_rows[cache.index_key_rows(layer, positions)]
    else:
        raw = cache.index_rows[cache.index_key_rows(layer, positions, group=group)]
    pooled = raw.view(rows, num_blocks, block, -1).float().mean(2).to(raw.dtype)
    normed = rms_norm_one_centered(pooled, norm_weight, eps)
    return apply_partial_rotary(normed, cos, sin)


def kv_page_views(cache: Qwen4DeviceCache, block: int) -> tuple[Tensor, Tensor]:
    """The arena's keys/values as 4-token pages with the same element addresses."""
    keys, values = cache.keys, cache.values
    _, page, heads, dim = keys.shape
    unit_stride = keys.stride(0)
    if unit_stride % (block * heads * dim):
        raise ValueError("KV unit stride is not a whole number of QSA pages")
    # Page index u * (unit_stride / page) + j addresses unit u's keys (j < 128 / block)
    # in the keys view and its values in the values view. The values view starts half
    # a unit in, so the last unit's second half lies past the arena: leave it out.
    page_elements = block * heads * dim
    total = keys.shape[0] * unit_stride // page_elements - page // block
    if (values.storage_offset() - keys.storage_offset()) != page * heads * dim:
        raise ValueError("Qwen4 KV unit is not keys then values")
    shape = (total, block, heads, dim)
    stride = (block * heads * dim, heads * dim, dim, 1)
    return (
        torch.as_strided(keys, shape, stride, storage_offset=keys.storage_offset()),
        torch.as_strided(values, shape, stride, storage_offset=values.storage_offset()),
    )


def eager_decode_wrapper(workspace: Tensor):
    return _decode_wrapper(workspace, None)


def _decode_wrapper(workspace: Tensor, buffers: tuple[Tensor, Tensor, Tensor] | None):
    from flashinfer import BatchDecodeWithPagedKVCacheWrapper

    if buffers is None:
        return BatchDecodeWithPagedKVCacheWrapper(
            workspace, "NHD", use_tensor_cores=True, backend="fa2"
        )
    indptr, indices, last = buffers
    return BatchDecodeWithPagedKVCacheWrapper(
        workspace,
        "NHD",
        use_cuda_graph=True,
        use_tensor_cores=True,
        paged_kv_indptr_buffer=indptr,
        paged_kv_indices_buffer=indices,
        paged_kv_last_page_len_buffer=last,
        backend="fa2",
    )


def _plan(wrapper, indptr, indices, last, geometry: QsaGeometry, **extra) -> None:
    wrapper.plan(
        indptr,
        indices,
        last,
        geometry.num_heads,
        geometry.num_kv_heads,
        geometry.head_dim,
        geometry.block,
        pos_encoding_mode="NONE",
        q_data_type=torch.bfloat16,
        kv_data_type=torch.bfloat16,
        o_data_type=torch.bfloat16,
        sm_scale=geometry.softmax_scale,
        disable_split_kv=True,
        **extra,
    )


class QsaSparseRun:
    """One forward's sparse attention: per layer, select, lay out pages, attend."""

    def __init__(
        self,
        cache: Qwen4DeviceCache,
        geometry: QsaGeometry,
        positions: Tensor,
        num_blocks: int,
        *,
        eager_wrapper: Any = None,
        graph: _GraphBuffers | None = None,
        queries_per_row: int | None = None,
        group: int = 0,
        shift: int = 0,
    ) -> None:
        if shift < 0:
            raise ValueError(f"QSA storage shift must be non-negative, got {shift}")
        if eager_wrapper is not None and graph is not None:
            raise ValueError("QSA attention cannot take both an eager wrapper and graph buffers")
        rows = cache.groups[group].slab_ids.shape[0]
        if queries_per_row is not None and positions.shape != (rows * queries_per_row,):
            raise ValueError("verification positions must be [rows * queries_per_row]")
        self.cache = cache
        self.geometry = geometry
        self.positions = positions
        self.num_blocks = num_blocks
        self.group = group
        self.shift = shift
        # Speculative verification: each cache row's T queries (row-major) score and
        # attend like decode queries, each against its own row's page table.
        self.queries_per_row = queries_per_row
        self.eager_wrapper = eager_wrapper
        self.graph = graph
        self.keys4, self.values4 = (
            kv_page_views(cache, geometry.block)
            if (eager_wrapper is not None or graph is not None)
            else (None, None)
        )
        self.page_rows: Tensor | None = None  # decode: built on the first layer's call
        self.units: Tensor | None = None  # split decode: KV units per page, built on the first layer's call

    @property
    def decode_queries(self) -> int:
        """Queries of a decode/verify run: one per cache row, or T per row when verifying."""
        rows = self.cache.groups[self.group].slab_ids.shape[0]
        return rows * (self.queries_per_row or 1)

    def _per_query(self, table: Tensor) -> Tensor:
        """[rows, ...] per-row table -> one row per decode/verify query (row-major)."""
        if self.queries_per_row is None:
            return table
        return verify_rows(table, self.queries_per_row)

    @property
    def top(self) -> int:
        """Selection width: block ids per query returned by :meth:`select`."""
        return min(self.geometry.top_blocks, self.num_blocks)

    def select(
        self,
        layer: int,
        index_query: Tensor,
        norm_weight: Tensor,
        eps: float,
        block_cos: Tensor,
        block_sin: Tensor,
        *,
        fused_select: bool = False,
        pdl: bool = False,
        return_counts: bool = True,
    ) -> tuple[Tensor, Tensor | None]:
        """Top blocks per query: (block ids [N, top] best first, valid counts [N] or None).

        One query per cache row (decode) scores blocks with the fused kernel over
        each row's complete blocks; a prompt chunk (one row, many queries) builds
        the row's block keys once and scores every query against them.
        """
        geometry = self.geometry
        rows = self.cache.groups[self.group].slab_ids.shape[0]
        if self.queries_per_row is not None or rows == index_query.shape[0]:
            if self.page_rows is None:
                self.page_rows = self._per_query(
                    index_page_rows(
                        self.cache,
                        rows,
                        self.num_blocks,
                        geometry.block,
                        group=self.group,
                        shift=self.shift,
                    )
                )
            use_radix = (
                index_query.is_cuda
                and self.positions.is_cuda
                and self.positions.dtype == torch.int64
                and self.positions.is_contiguous()
            )
            scores = block_scores(
                self.cache.index_rows,
                self.page_rows,
                layer,
                index_query,
                self.positions,
                norm_weight,
                eps,
                block_cos,
                block_sin,
                geometry.block,
                shift=self.shift,
                fill_invalid=not use_radix,
                pdl=pdl if use_radix else False,
                align_stride=4 if use_radix else 1,
            )
            return select_from_scores(
                scores,
                self.positions,
                geometry.block,
                geometry.top_blocks,
                pdl=pdl if use_radix else False,
                return_counts=return_counts,
            )
        if fused_select and self.shift != 0 and rows == 1 and index_query.is_cuda:
            if self.page_rows is None:
                self.page_rows = index_page_rows(
                    self.cache,
                    1,
                    self.num_blocks,
                    geometry.block,
                    group=self.group,
                    shift=self.shift,
                )[0].contiguous()
            selected = qsa_select_blocks_fused(
                index_query,
                self.cache.index_rows,
                self.page_rows,
                self.positions,
                norm_weight,
                block_cos,
                block_sin,
                layer,
                block=geometry.block,
                top_blocks=geometry.top_blocks,
                eps=eps,
                shift=self.shift,
                pdl=False,
                sorted_output=True,
            )
            complete = torch.div(self.positions + 1, geometry.block, rounding_mode="floor")
            return selected, torch.clamp(complete, max=min(geometry.top_blocks, self.num_blocks))
        keys = block_keys(
            self.cache,
            layer,
            self.num_blocks,
            norm_weight,
            eps,
            block_cos,
            block_sin,
            geometry.block,
            group=self.group,
            shift=self.shift,
        )
        return select_blocks(index_query, keys, self.positions, geometry)

    def run(
        self,
        layer: int,
        query: Tensor,
        index_query: Tensor,
        norm_weight: Tensor,
        eps: float,
        block_cos: Tensor,
        block_sin: Tensor,
    ) -> Tensor:
        """query [N, H, D]; index_query [N, H_idx, d]. Returns [N, H, D]."""
        if self.shift != 0:
            raise ValueError("FlashInfer 4-token paged decode does not support shifted storage")
        if self.eager_wrapper is None and self.graph is None:
            raise ValueError("FlashInfer QSA attention requires an eager wrapper or graph buffers")
        geometry = self.geometry
        selected, counts = self.select(
            layer, index_query, norm_weight, eps, block_cos, block_sin
        )
        layer_pages = layer * geometry.pages_per_unit
        if self.graph is None:
            indptr, base, last = sparse_pages(
                self.cache, selected, counts, self.positions, geometry
            )
            pages = base + layer_pages
            wrapper = self.eager_wrapper
            _plan(wrapper, indptr, pages, last, geometry)
        else:
            buffers = self.graph
            sparse_pages(
                self.cache, selected, counts, self.positions, geometry,
                out_indptr=buffers.indptr,
                out_indices=buffers.base,
                out_last=buffers.last,
            )
            torch.add(buffers.base, layer_pages, out=buffers.pages)
            wrapper = buffers.wrapper
        return wrapper.run(query, (self.keys4, self.values4))

    def decode_gated(
        self,
        layer: int,
        query: Tensor,
        gate: Tensor,
        index_query: Tensor,
        norm_weight: Tensor,
        eps: float,
        block_cos: Tensor,
        block_sin: Tensor,
        *,
        pdl: bool,
        query_chunk: int = 1024,
        force_splits: int | None = None,
        fused_select: bool = False,
    ) -> Tensor:
        """Split-KV decode (qsa_decode.py), one query per cache row (T per row when verifying,
        or many prompt queries against one cache row): query and gate [N, H, D] give
        ``attention(query) * sigmoid(gate)`` [N, H * D]. Reads the selected blocks straight from
        the 128-token KV units: no per-layer page list and no FlashInfer plan."""
        geometry = self.geometry
        rows = self.cache.groups[self.group].slab_ids.shape[0]
        prompt_queries = rows == 1 and self.queries_per_row is None and query.shape[0] > 1
        if query.shape[0] != self.decode_queries and not prompt_queries:
            raise ValueError("split QSA decode takes one query per cache row (T when verifying)")
        selected, _ = self.select(
            layer,
            index_query,
            norm_weight,
            eps,
            block_cos,
            block_sin,
            fused_select=fused_select,
            pdl=pdl,
            return_counts=False,
        )
        if self.units is None:
            self.units = self._per_query(
                unit_rows(
                    self.cache,
                    rows,
                    self.num_blocks,
                    geometry.block,
                    group=self.group,
                    shift=self.shift,
                )
            ).contiguous()
        keys, values = (
            self.cache.kv_tensors(self.group)
            if self.group != 0
            else (self.cache.keys, self.cache.values)
        )
        count = query.shape[0]
        if count <= query_chunk:
            return qsa_decode(
                query.contiguous(),
                gate,
                keys,
                values,
                self.units,
                layer,
                selected,
                self.positions,
                scale=geometry.softmax_scale,
                block=geometry.block,
                pdl=pdl,
                shift=self.shift,
                force_splits=force_splits,
            )
        chunks = []
        for start in range(0, count, query_chunk):
            end = min(count, start + query_chunk)
            chunk_units = self.units if self.units.shape[0] == 1 else self.units[start:end]
            chunks.append(
                qsa_decode(
                    query[start:end].contiguous(),
                    gate[start:end],
                    keys,
                    values,
                    chunk_units,
                    layer,
                    selected[start:end],
                    self.positions[start:end],
                    scale=geometry.softmax_scale,
                    block=geometry.block,
                    pdl=pdl,
                    shift=self.shift,
                    force_splits=force_splits,
                )
            )
        return torch.cat(chunks, dim=0)

    def prefill_gated(
        self,
        layer: int,
        query: Tensor,
        gate: Tensor,
        index_query: Tensor,
        norm_weight: Tensor,
        eps: float,
        block_cos: Tensor,
        block_sin: Tensor,
        *,
        pdl: bool,
        out: Tensor | None = None,
    ) -> Tensor:
        """Fused SM90 block-sparse QSA prefill (qsa_prefill.py) over one cache row's
        sparse prompt queries: query and gate [N, H, D] give ``attention(query) * sigmoid(gate)``
        [N, H * D]. Caches the row's per-page index bases and KV unit ids across layers."""
        geometry = self.geometry
        rows = self.cache.groups[self.group].slab_ids.shape[0]
        if rows != 1 or self.shift != 0:
            raise ValueError(f"prefill_gated expects a single unshifted cache row, got rows={rows} shift={self.shift}")
        if self.page_rows is None:
            self.page_rows = index_page_rows(
                self.cache, 1, self.num_blocks, geometry.block, group=self.group
            )[0].contiguous()
        if self.units is None:
            self.units = (
                unit_rows(self.cache, 1, self.num_blocks, geometry.block, group=self.group)[0]
                .to(torch.int32)
                .contiguous()
            )
        return qsa_prefill(
            query,
            gate,
            index_query,
            self.cache.keys,
            self.cache.values,
            self.cache.index_rows,
            self.units,
            self.page_rows,
            self.positions,
            norm_weight,
            block_cos,
            block_sin,
            layer,
            scale=geometry.softmax_scale,
            block=geometry.block,
            top_blocks=geometry.top_blocks,
            eps=eps,
            pdl=pdl,
            out=out,
        )


@dataclass(frozen=True, slots=True)
class QsaPromptPart:
    """One selector of a prompt forward's sparse queries: its run (cache rows and
    device positions), the same positions on the host, and its block rotary."""

    run: QsaSparseRun
    host_positions: tuple[int, ...]
    rotary: tuple[Tensor, Tensor]


class QsaPromptRun:
    """Every QSA query of one packed prompt forward.

    In reference mode (``fused=False``), every part shares one FlashInfer plan: the CSR
    is computed on the host (:func:`stack_page_lists`) and planned once per forward, and
    each layer selects blocks per part and rewrites page ids in place.

    In fused mode (``fused=True``), single-query-per-row parts run ``decode_gated``
    (split-KV) and multi-query parts run ``prefill_gated`` (SM90 adaptive block-sparse
    prefill) with fused sigmoid gating, skipping the CSR, ``sparse_pages`` and FlashInfer.
    """

    def __init__(
        self,
        parts: list[QsaPromptPart],
        geometry: QsaGeometry,
        wrapper: Any,
        *,
        fused: bool = False,
        pdl: bool = False,
    ) -> None:
        if not parts:
            raise ValueError("a QSA prompt run needs at least one part")
        if any(part.run.positions.numel() != len(part.host_positions) for part in parts):
            raise ValueError("QSA part's host and device positions disagree")
        self.parts, self.geometry, self.wrapper = parts, geometry, wrapper
        self.fused = fused
        self.pdl = pdl
        spans: list[tuple[int, int]] = []
        offset = 0
        for part in parts:
            count = len(part.host_positions)
            spans.append((offset, offset + count))
            offset += count
        self.query_spans = tuple(spans)
        self.total_queries = offset
        if fused:
            self.lists = None
            self.pages = None
            self.keys4 = self.values4 = None
        else:
            self.lists = stack_page_lists(
                [(part.host_positions, part.run.top) for part in parts], geometry.block
            )
            device = parts[0].run.positions.device
            self.pages = torch.empty(self.lists.entries, dtype=torch.int32, device=device)
            _plan(wrapper, self.lists.indptr, self.pages, self.lists.last, geometry)
            self.keys4, self.values4 = parts[0].run.keys4, parts[0].run.values4

    def run(
        self, layer: int, query: Tensor, index_query: Tensor, norm_weight: Tensor, eps: float
    ) -> Tensor:
        """query [N, H, D]; index_query [N, H_idx, d] in part order. Returns [N, H, D]."""
        if self.fused:
            raise RuntimeError("fused QsaPromptRun requires run_gated")
        lists = self.lists
        assert lists is not None and self.pages is not None
        if query.shape[0] != lists.queries:
            raise ValueError("QSA prompt queries disagree with the planned parts")
        geometry = self.geometry
        layer_pages = layer * geometry.pages_per_unit
        for part, span, (first, stop) in zip(
            self.parts, lists.spans, lists.query_spans, strict=True
        ):
            run = part.run
            selected, counts = run.select(
                layer, index_query[first:stop], norm_weight, eps, *part.rotary
            )
            _, base, _ = sparse_pages(run.cache, selected, counts, run.positions, geometry)
            place_part_pages(self.pages, base, span, layer_pages)
        return self.wrapper.run(query, (self.keys4, self.values4))

    def run_gated(
        self,
        layer: int,
        query: Tensor,
        gate: Tensor,
        index_query: Tensor,
        norm_weight: Tensor,
        eps: float,
        *,
        out: Tensor | None = None,
    ) -> Tensor:
        """query and gate [N, H, D]; index_query [N, H_idx, d]. Returns [N, H * D]."""
        if query.shape[0] != self.total_queries:
            raise ValueError("QSA prompt queries disagree with the planned parts")
        if not self.fused:
            attended = self.run(layer, query, index_query, norm_weight, eps)
            gated = sigmoid_gate(attended[None], gate[None])[0]
            if out is not None:
                out.copy_(gated)
                return out
            return gated
        if len(self.parts) == 1:
            part = self.parts[0]
            run = part.run
            if run.cache.groups[0].slab_ids.shape[0] == self.total_queries and run.num_blocks > 0:
                gated = run.decode_gated(
                    layer,
                    query if query.is_contiguous() else query.contiguous(),
                    gate,
                    index_query,
                    norm_weight,
                    eps,
                    *part.rotary,
                    pdl=self.pdl,
                )
                if out is not None:
                    out.copy_(gated)
                    return out
                return gated
            return run.prefill_gated(
                layer,
                query,
                gate,
                index_query,
                norm_weight,
                eps,
                *part.rotary,
                pdl=self.pdl,
                out=out,
            )
        target = (
            out
            if out is not None
            else torch.empty(
                (self.total_queries, query.shape[1] * query.shape[2]),
                dtype=query.dtype,
                device=query.device,
            )
        )
        for part, (first, stop) in zip(self.parts, self.query_spans, strict=True):
            run = part.run
            q_part = query[first:stop]
            g_part = gate[first:stop]
            iq_part = index_query[first:stop]
            if run.cache.groups[0].slab_ids.shape[0] == stop - first and run.num_blocks > 0:
                target[first:stop] = run.decode_gated(
                    layer,
                    q_part if q_part.is_contiguous() else q_part.contiguous(),
                    g_part,
                    iq_part,
                    norm_weight,
                    eps,
                    *part.rotary,
                    pdl=self.pdl,
                )
            else:
                run.prefill_gated(
                    layer,
                    q_part,
                    g_part,
                    iq_part,
                    norm_weight,
                    eps,
                    *part.rotary,
                    pdl=self.pdl,
                    out=target[first:stop],
                )
        return target


class QsaShiftedPromptRun:
    """Sparse prompt queries against shifted storage (``MTP_GROUP``), run via ``qsa_decode``.

    FlashInfer's 4-token paged decode assumes unshifted 4-token alignment; ``qsa_decode``
    addresses each token directly and applies ``sigmoid(gate)`` in its merge kernel."""

    def __init__(self, parts: list[QsaPromptPart], *, fused: bool = False) -> None:
        if not parts:
            raise ValueError("a shifted QSA prompt run needs at least one part")
        if any(part.run.positions.numel() != len(part.host_positions) for part in parts):
            raise ValueError("QSA part's host and device positions disagree")
        self.parts = parts
        self.fused = bool(fused)
        spans, cursor = [], 0
        for part in parts:
            count = len(part.host_positions)
            spans.append((cursor, cursor + count))
            cursor += count
        self.query_spans = tuple(spans)
        self.queries = cursor

    def run_gated(
        self,
        layer: int,
        query: Tensor,
        gate: Tensor,
        index_query: Tensor,
        norm_weight: Tensor,
        eps: float,
    ) -> Tensor:
        """query, gate [N, H, D]; index_query [N, H_idx, d] -> gated [N, H * D]."""
        if query.shape[0] != self.queries:
            raise ValueError("shifted QSA prompt queries disagree with the planned parts")
        out = torch.empty(
            (self.queries, query.shape[1] * query.shape[2]),
            dtype=query.dtype,
            device=query.device,
        )
        for part, (first, stop) in zip(self.parts, self.query_spans, strict=True):
            out[first:stop] = part.run.decode_gated(
                layer,
                query[first:stop],
                gate[first:stop],
                index_query[first:stop],
                norm_weight,
                eps,
                *part.rotary,
                pdl=False,
                force_splits=None if (self.fused and query.is_cuda and (stop - first) <= 64) else 1,
                fused_select=self.fused,
            )
        return out


@dataclass(slots=True)
class _GraphBuffers:
    wrapper: Any
    indptr: Tensor
    base: Tensor
    pages: Tensor
    last: Tensor


def graph_buffers(
    batch: int, num_blocks: int, geometry: QsaGeometry, workspace: Tensor
) -> _GraphBuffers:
    """Fixed CSR buffers and a once-planned no-split FA2 decode wrapper."""
    device = workspace.device
    top = min(geometry.top_blocks, num_blocks)
    capacity = batch * (top + 1) + 1
    indptr = torch.arange(batch + 1, dtype=torch.int32, device=device)
    base = torch.zeros(capacity, dtype=torch.int32, device=device)
    pages = torch.zeros_like(base)
    last = torch.ones(batch, dtype=torch.int32, device=device)
    wrapper = _decode_wrapper(workspace, (indptr, pages, last))
    _plan(wrapper, indptr, pages, last, geometry, non_blocking=False)
    return _GraphBuffers(wrapper, indptr, base, pages, last)


__all__ = [
    "QsaGeometry",
    "QsaPromptPart",
    "QsaPromptRun",
    "QsaShiftedPromptRun",
    "QsaSparseRun",
    "apply_partial_rotary",
    "block_keys",
    "graph_buffers",
    "kv_page_views",
    "rms_norm_one_centered",
    "select_blocks",
    "sigmoid_gate",
    "sparse_pages",
]
