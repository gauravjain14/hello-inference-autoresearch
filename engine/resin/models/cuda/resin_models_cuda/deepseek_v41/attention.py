"""Pinned FlashMLA packed KV and prepared fused attention projections."""

from functools import lru_cache, partial

import torch
from torch import nn
from torch.nn import functional as F

from resin_models_cuda.deepseek_v41.kernels import act_quant, fp4_act_quant, unpack_kv
from resin_models_cuda.deepseek_v41.linear import PreparedLinear, weight_scale_rows
from resin_models_cuda.mega_moe import prepare_weights


def pack_kv(value, *, fp4=False):
    data, scales = (
        fp4_act_quant(value, 16, scale_dtype=torch.float8_e4m3fn)
        if fp4
        else act_quant(value, 32, "ue8m0", torch.float8_e8m0fnu)
    )
    return torch.cat((data.view(torch.uint8), scales.view(torch.uint8)), -1)


def store_kv(cache, indices, values):
    indices = indices.flatten().long()
    valid = indices >= 0
    indices = indices[valid]
    cache[indices // cache.shape[1], indices % cache.shape[1], 0] = values.reshape(
        -1, values.shape[-1]
    )[valid]


def gather_kv(cache, indices):
    if not indices.numel():
        return cache.new_empty(0, 512, dtype=torch.bfloat16)
    return unpack_kv(cache, indices.flatten().int())


def _prefill_window_layout(attention, cache, metadata, capacity, runtime):
    """(history cache rows [1, n], per-query window indices into them [b, t, window]); shared by every layer."""
    layout = runtime.setdefault("prefill_layout", {})
    if "window" not in layout:
        positions = metadata.positions
        lower = runtime.get("swa_start", 0)
        start = max(lower, capacity - positions.shape[1] - attention.window_size + 1)
        history = torch.arange(start, max(start, capacity), device=positions.device)[
            None
        ]
        columns = torch.arange(attention.window_size, device=positions.device)
        counts = (positions + 1).clamp_max(attention.window_size)
        windows = positions[..., None] + 1 - counts[..., None] + columns
        visible = (
            (columns < counts[..., None])
            & (windows >= lower)
            & metadata.valid_token_mask.reshape_as(positions)[..., None]
        )
        layout["window"] = (
            cache.window_rows(history),
            torch.where(visible, windows - start, -1),
        )
    return layout["window"]


def _prefill_compressed_layout(attention, cache, metadata, capacity, runtime):
    """Cache rows of every compressed position of this layer's ratio ([1, capacity // ratio])."""
    layout = runtime.setdefault("prefill_layout", {})
    ratio = attention.ratio
    if ratio not in layout:
        positions = (
            torch.arange(capacity // ratio, device=metadata.positions.device)[None]
            * ratio
        )
        layout[ratio] = cache.compressed_rows(attention.layer_id, ratio, positions)
    return layout[ratio]


def prefill_inputs(attention, cache, metadata, capacity, runtime):
    """Reuse gather addresses and each shared compressed source within a forward."""
    rows, indices = _prefill_window_layout(attention, cache, metadata, capacity, runtime)
    values = gather_kv(cache.window_cache(attention.layer_id), rows)
    if not attention.ratio:
        return values, indices
    compressed = _prefill_compressed_layout(attention, cache, metadata, capacity, runtime)
    owner = cache.geometry.compressed_offsets[attention.layer_id]
    shared = runtime.setdefault("prefill_compressed", {})
    if owner not in shared:
        shared[owner] = gather_kv(cache.compressed_cache(attention.layer_id), compressed)
    selected = runtime["indices"]
    indices = torch.cat(
        (indices, torch.where(selected >= 0, selected + values.shape[0], -1)), -1
    )
    return torch.cat((values, shared[owner])), indices


class NativeRowOverflow:
    """Per-layer flags for K1 prefill indices outside their native row table ([layers, 2]: window, compressed). A
    forward's layers share its window rows, so their flag names the layer that translated them.

    On the GPU, gathering with an out-of-range index would fault the device (an asynchronous device-side assert) and
    lose the CUDA context on that rank alone; its peer ranks would then wait in the forward's expert all-to-all instead
    of failing with it. A rank failing alone in a prefill was observed as such a peer hang in a distributed replay
    repro: the prefilling rank raised on an empty window row table (now handled by _native_rows) and its peer waited
    in the expert dispatch until the transport timed out. So _native_rows clamps every index and sets its layer's flag
    on the device, without a host sync (also safe under graph capture). The runner clears the flags before each
    prefill step, stages their host copy behind the step's work and checks it after the step's existing output sync,
    where an error fails every rank together.
    """

    tables = ("window", "compressed")

    def __init__(self, layers):
        self.flags = torch.zeros(layers, len(self.tables), dtype=torch.bool)
        self._host = torch.zeros(
            self.flags.shape,
            dtype=torch.bool,
            device="cpu",
            pin_memory=self.flags.is_cuda,
        )

    def reset(self):
        """Clear the flags before a prefill step's first row, so they describe that step only: also after a step that
        raised before stage() or check(), whose flags would otherwise fail the next step under the wrong name."""
        self.flags.zero_()

    def stage(self):
        """Queue the flags' copy to the host; the stream's next host sync completes it."""
        self._host.copy_(self.flags, non_blocking=True)

    def check(self):
        """After a host sync that follows stage(): raise if the step set any flag."""
        if not self._host.any():
            return
        flagged = ", ".join(
            f"layer {layer} {self.tables[table]}"
            for layer, table in self._host.nonzero().tolist()
        )
        raise RuntimeError(
            "DeepSeek-V4.1 K1 prefill clamped an out-of-range sparse attention index for its native KV row table "
            f"({flagged}); this step's attention outputs are invalid"
        )


def _native_rows(table, indices, overflow):
    """Translate indices into ``table`` (-1 = none) to native cache rows, also when ``table`` is empty.

    Every index is -1 when nothing is visible, e.g. the SWA history of a bounded-replay chunk that ends before
    the replay suffix (swa_start >= chunk end), which has no history rows at all. Indexing that empty table would
    raise on the prefilling rank alone, in the prefill boundary layer's attention, while its expert-parallel peers
    wait in the same layer's FlashInfer expert dispatch. Any other index outside the table (below -1, or past its
    end) is a bug, but gathering with it would be a device-side assert on the GPU, which would hang those peers too.
    It is clamped instead (below -1 to none, past the end to the last row) and sets the 0-d device flag ``overflow``,
    for the runner to raise at its host sync (NativeRowOverflow).

    On the GPU this is one launch (hopper.native_rows); _native_rows_torch is its CPU path and reference.
    """
    if indices.is_cuda:
        from resin_models_cuda.deepseek_v41.hopper import native_rows

        return native_rows(table, indices, overflow)
    return _native_rows_torch(table, indices, overflow)


def _native_rows_torch(table, indices, overflow):
    """_native_rows in torch: its CPU path, the reference of hopper.native_rows and its fallback without Triton."""
    table = table.reshape(-1)
    overflow.logical_or_(((indices < -1) | (indices >= table.numel())).any())
    if not table.numel():
        return torch.full_like(indices, -1, dtype=torch.int32)
    rows = table[indices.clamp(0, table.numel() - 1).long()]
    return torch.where(indices >= 0, rows, -1).int()


def prefill_native_rows(attention, cache, metadata, capacity, runtime):
    """Prefill on Hopper's native-row attention kernel (K1): the window and selected compressed keys as cache-row
    indices ([b, t, window] and [b, t, topk], -1 = none) instead of BF16 copies of the history. Window rows are the
    same for every layer of a chunk and are translated once; compressed rows follow each layer's selection. An index
    outside its table is clamped and flagged in ``attention.native_row_overflow`` ([window, compressed])."""
    layout = runtime.setdefault("prefill_layout", {})
    overflow = attention.native_row_overflow
    if "window_native" not in layout:
        rows, indices = _prefill_window_layout(attention, cache, metadata, capacity, runtime)
        layout["window_native"] = _native_rows(rows, indices, overflow[0])
    window = layout["window_native"]
    if not attention.ratio:
        return window, None
    compressed = _prefill_compressed_layout(attention, cache, metadata, capacity, runtime)
    return window, _native_rows(compressed, runtime["indices"], overflow[1])


def padded_indices(indices):
    indices = indices.int()
    padding = -indices.shape[-1] % 8
    return (F.pad(indices, (0, padding), value=-1) if padding else indices).contiguous()


class QueryProjection(PreparedLinear):
    def __init__(self, source, heads, dim, index_source=None):
        super().__init__(source, *((index_source,) if index_source is not None else ()))
        from flash_mla import fused_norm_rope_attn_rope_cast as fused

        self.query_width = heads * dim
        weight, scales = fused.permute_q_b_proj(
            (self.weight[: self.query_width], self.scale[: self.query_width]),
            heads,
            dim,
        )
        if index_source is None:
            # A single prepared projection shares its checkpoint storage.
            # Own the permuted tensors rather than modifying that source.
            self.weight, self.scale = weight.detach(), scales.detach()
        else:
            # Only attention Q is permuted; the appended index Q keeps its
            # ordinary head layout and the packed scales keep their TMA stride.
            self.weight[: self.query_width].copy_(weight)
            self.scale[: self.query_width].copy_(scales)

    def forward(self, value):
        return self.project(value)[0]

    def project(self, hidden):
        output = super().forward(hidden)
        return (
            output[..., : self.query_width],
            output[..., self.query_width :] if len(self.widths) > 1 else None,
        )


class OutputProjection(nn.Module):
    """Grouped O-A projection with a fused block32 FP8 epilogue for O-B."""

    weight: torch.Tensor
    scale: torch.Tensor

    def __init__(self, source, groups, rank, *, fp8_output=True):
        super().__init__()
        from flash_mla import fused_norm_rope_attn_rope_cast as fused

        if fp8_output and groups * rank % 128:
            raise ValueError(
                "packed output scales require groups * rank divisible by 128"
            )
        width = source.weight.shape[-1]
        weight = source.weight.reshape(groups, rank, width)
        scales = weight_scale_rows(source).reshape(groups, rank, width // 32)
        weight, scales = prepare_weights(weight, scales)
        weight, scales = fused.permute_wv_proj((weight, scales), width // 512, 512)
        self.register_buffer("weight", weight.detach())
        self.register_buffer("scale", scales.detach())
        self.fp8_output = fp8_output

    def forward(self, values, scales):
        import deep_gemm

        # This layout helper copies Float32 words; keep the packed UE8M0 bits.
        scales = (
            deep_gemm.get_mn_major_tma_aligned_tensor(
                scales.transpose(0, 1).view(torch.float32)
            )
            .view(torch.int32)
            .transpose(0, 1)
        )
        rows, groups, rank = values.shape[0], *self.weight.shape[:2]
        output = values.new_empty(
            rows,
            groups,
            rank,
            dtype=torch.float8_e4m3fn if self.fp8_output else torch.bfloat16,
        )
        if self.fp8_output:
            # Scales describe the flattened groups, not separate padded groups.
            # This is DeepInfer's fp8_einsum -> ReplicatedLinear tuple boundary.
            output_scales = torch.empty_strided(
                (rows, groups * rank // 128),
                (1, deep_gemm.get_tma_aligned_size(rows, 4)),
                dtype=torch.int32,
                device=values.device,
            )
            output = (output, output_scales)
        deep_gemm.fp8_einsum(
            "bhr,hdr->bhd",
            (values, scales),
            (self.weight, self.scale),
            output,
            recipe=(1, 1, 32),
        )
        return output


def finish_output(attention, context):
    """Keep grouped values and packed scales paired until the final GEMM."""
    output = attention.wo_a(*context)
    value = (
        (output[0].flatten(1), output[1])
        if isinstance(output, tuple)
        else output.flatten(1)
    )
    return attention.wo_b(value)


@lru_cache(2)
def _cos_sin(freqs):
    return torch.cat((freqs.real, freqs.imag), -1).contiguous()


def prepare_attention(attention):
    from resin_models_cuda.deepseek_v41.compressor import PreparedCompressor
    from resin_models_cuda.deepseek_v41.hopper import is_hopper

    if is_hopper(attention.attn_sink.device):
        return _prepare_attention_hopper(attention)

    # DeepInfer merges these projections before lowering so their input cast
    # and GEMM are shared. The separate KV projection is retained for DFlash's
    # store-only pass, which must not compute Q.
    attention.qkv_projection = PreparedLinear(attention.wq_a, attention.wkv)
    attention.project_input = partial(project_input, attention)
    attention.wq_b = QueryProjection(
        attention.wq_b,
        attention.n_local_heads,
        attention.head_dim,
        attention.indexer.wq_b if hasattr(attention, "indexer") else None,
    )
    attention.project_query = attention.wq_b.project
    if hasattr(attention, "compressor"):
        attention.compressor = PreparedCompressor(attention.compressor)
    attention.wo_a = OutputProjection(
        attention.wo_a, attention.n_local_groups, attention.o_lora_rank
    )
    attention.register_buffer(
        "cos_sin",
        _cos_sin(attention.freqs_cis),
        persistent=False,
    )


class HopperQueryProjection(PreparedLinear):
    """sm90: Q-B (+ appended index Q-B) in the plain head layout; FlashMLA's permutation is sm100-only."""

    def __init__(self, source, heads, dim, index_source=None):
        super().__init__(source, *((index_source,) if index_source is not None else ()))
        self.query_width = heads * dim

    def forward(self, value):
        return self.project(value)[0]

    def project(self, hidden):
        output = super().forward(hidden)
        return (
            output[..., : self.query_width],
            output[..., self.query_width :] if len(self.widths) > 1 else None,
        )


def _prepare_attention_hopper(attention):
    """sm90 lowering: same fused projections, plain Q layout; grouped O-A from hopper.output_projection (the BF16
    wo_a bmm, or one FP8 launch on the native backend)."""
    from resin_models_cuda.deepseek_v41.compressor import PreparedCompressor
    from resin_models_cuda.deepseek_v41.hopper import output_projection, vllm_prefill_attention

    # Resolve vLLM's prefill path (the default; ARC_HOPPER_ATTN_PREFILL=native disables it) and its FlashMLA build at
    # load, not mid-forward.
    vllm_prefill_attention(attention.attn_sink.device)
    attention.qkv_projection = PreparedLinear(attention.wq_a, attention.wkv)
    attention.project_input = partial(project_input, attention)
    attention.wq_b = HopperQueryProjection(
        attention.wq_b,
        attention.n_local_heads,
        attention.head_dim,
        attention.indexer.wq_b if hasattr(attention, "indexer") else None,
    )
    attention.project_query = attention.wq_b.project
    if hasattr(attention, "compressor"):
        attention.compressor = PreparedCompressor(attention.compressor)
    attention.wo_a = output_projection(
        attention.wo_a, attention.n_local_groups, attention.o_lora_rank
    )
    attention.register_buffer(
        "cos_sin",
        _cos_sin(attention.freqs_cis),
        persistent=False,
    )


def project_input(attention, hidden):
    query, kv = attention.qkv_projection(hidden).split(
        (attention.q_lora_rank, attention.head_dim), dim=-1
    )
    return attention.q_norm(query), kv


def store_attention_kv(attention, value, positions, cache, slots, *, compressed=False):
    """DeepInfer's one-pass RMSNorm/RoPE/quantization/paged store."""
    from resin_models_cuda.deepseek_v41.upstream.fused_transform import (
        CastArgs,
        KVCacheOutArgs,
        NormArgs,
        RopeArgs,
        fused_norm_rope_hadamard_cast_store_kvcache,
    )

    fused_norm_rope_hadamard_cast_store_kvcache(
        value.reshape(-1, attention.head_dim),
        norm_args=None
        if compressed
        else NormArgs(attention.kv_norm.weight, attention.kv_norm.eps),
        rope_args=RopeArgs(
            positions.flatten().int(),
            attention.cos_sin,
            attention.rope_head_dim,
            is_neox=False,
        ),
        cast_args=CastArgs(
            "e2m1" if compressed else "e4m3",
            16 if compressed else 32,
            round_sf=not compressed,
            sf_format="e4m3" if compressed else "ue8m0",
        ),
        out_args=KVCacheOutArgs(cache, slots.flatten().int()),
    )


def fused_attention(
    attention,
    query,
    positions,
    cache,
    indices,
    *,
    extra_cache=None,
    extra_indices=None,
    prefill=False,
):
    from resin_models_cuda.deepseek_v41.hopper import hopper_fused_attention, is_hopper

    if is_hopper(query.device):
        return hopper_fused_attention(
            attention,
            query,
            positions,
            cache,
            indices,
            extra_cache=extra_cache,
            extra_indices=extra_indices,
            prefill=prefill,
        )
    from flash_mla import fused_norm_rope_attn_rope_cast as fused

    common = (
        False,
        0.0,
        positions.flatten().int(),
        False,
        attention.rope_head_dim,
        attention.cos_sin,
        attention.n_local_groups,
        32,
        True,
        True,
        True,
    )
    query = query.reshape(-1, attention.n_local_heads, attention.head_dim)
    indices = padded_indices(indices.reshape(-1, indices.shape[-1]))
    if prefill:
        values, scales, _, _ = fused.prefill(
            *common,
            q=query,
            kv=cache,
            indices=indices[:, None],
            sm_scale=attention.softmax_scale,
            attn_sink=attention.attn_sink,
        )
    else:
        values, scales, _ = fused.decode(
            *common,
            q=query,
            k_cache=cache,
            indices_in_kvcache=indices,
            extra_k_cache=extra_cache,
            extra_indices_in_kvcache=None
            if extra_indices is None
            else padded_indices(extra_indices.reshape(indices.shape[0], -1)),
            sm_scale=attention.softmax_scale,
            attn_sink=attention.attn_sink,
        )
    return values, scales
