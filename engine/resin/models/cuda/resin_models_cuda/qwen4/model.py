"""Qwen4 (qwen4_moe) text model for Resin: hyper-connections, PLE, GDN, QSA, FP8 MoE.

Parameter names match the checkpoint (``model.language_model.*``, ``lm_head``) except
the routed experts, which load stacked into ``experts.w13``/``experts.w2``. The math
follows the checkpoint's reference implementation (``modeling_qwen4_exp.py``) op for
op in BF16/FP32 where it rounds; the stand-in kernels each name their origin.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Callable
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from resin_models_cuda.qwen4 import conv_prefill, norms
from resin_models_cuda.qwen4.attention import apply_partial_rotary, rms_norm_one_centered
from resin_models_cuda.qwen4.config import Qwen4Config
from resin_models_cuda.qwen4.gdn_fused import counters_for as gdn_counters_for
from resin_models_cuda.qwen4.hyper import apply_pending, hyper_decode, pad_projection, prefill_mode
from resin_models_cuda.qwen4.hyper import counters_for as hyper_counters_for
from resin_models_cuda.qwen4.indexing import ngram_token_shifts
from resin_models_cuda.qwen4.moe import fused_experts_fp8
from resin_models_cuda.qwen4.moe_decode import (
    MAX_DECODE_ROWS,
    TOPK,
    block_operands,
    counters_for,
    decode_mode,
    moe_decode,
)
from resin_models_cuda.qwen4.moe_prefill import (
    EXPERTS as PREFILL_EXPERTS,
)
from resin_models_cuda.qwen4.moe_prefill import (
    HIDDEN as PREFILL_HIDDEN,
)
from resin_models_cuda.qwen4.moe_prefill import (
    INTER as PREFILL_INTER,
)
from resin_models_cuda.qwen4.moe_prefill import (
    block_operands_prefill,
    moe_prefill,
)
from resin_models_cuda.qwen4.moe_prefill import prefill_mode as moe_prefill_mode
from resin_models_cuda.qwen4.packing import (
    PackedRows,
    PrefillCheckpointCapture,
    extract_conv_tails,
    extract_ngram_tails,
)
from resin_models_cuda.qwen4.pdl import decode_pdl
from resin_models_cuda.qwen4.ple import (
    ple_decode_fused,
    ple_decode_ngram_lookup,
    ple_ngram_gather_dequant,
    resolve_table_device_ptr,
)

_LOG = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# n-gram hashing (reference: _splitmix64, _build_layer_multipliers, primes)
_MASK64 = (1 << 64) - 1
_SPLITMIX_GAMMA = 0x9E3779B97F4A7C15
_SPLITMIX_M1 = 0xBF58476D1CE4E5B9
_SPLITMIX_M2 = 0x94D049BB133111EB
_PRIME_1 = 10007


def _splitmix64(value: int) -> int:
    value = (value + _SPLITMIX_GAMMA) & _MASK64
    value = ((value ^ (value >> 30)) * _SPLITMIX_M1) & _MASK64
    value = ((value ^ (value >> 27)) * _SPLITMIX_M2) & _MASK64
    return (value ^ (value >> 31)) & _MASK64


def layer_multipliers(vocab: int, ngram_size: int, ple_index: int, seed: int) -> list[int]:
    multiplier_max = ((1 << 63) - 1) // max(vocab, 1)
    half_bound = max(1, multiplier_max // 2)
    base_seed = seed + _PRIME_1 * ple_index
    return [
        2 * (_splitmix64((base_seed + _SPLITMIX_GAMMA * (index + 1)) & _MASK64) % half_bound)
        + 1
        for index in range(ngram_size)
    ]


def _is_prime(value: int) -> bool:
    if value < 2:
        return False
    if value % 2 == 0:
        return value == 2
    return all(value % divisor for divisor in range(3, math.isqrt(value) + 1, 2))


def ngram_head_sizes(config: Qwen4Config, ple_index: int) -> tuple[list[int], list[int]]:
    """Prime vocabulary size and row offset of each hashed head of one PLE module."""
    sizes, offsets, total = [], [], 0
    prime = config.ngram_vocab_size_base - 1
    first = ple_index * config.ngram_heads
    found = 0
    while len(sizes) < config.ngram_heads:
        prime += 1
        while not _is_prime(prime):
            prime += 1
        found += 1
        if found > first:
            sizes.append(prime)
            offsets.append(total)
            total += prime
    return sizes, offsets


class Qwen4RMSNorm(nn.Module):
    """One-centered RMSNorm, optionally per ``group`` features (reference math)."""

    def __init__(self, dim: int, eps: float, group: int | None = None) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(dim))
        self.eps = eps
        self.group = group

    def forward(self, x: Tensor) -> Tensor:
        if self.group is None:
            return rms_norm_one_centered(x, self.weight, self.eps)
        grouped = x.float().unflatten(-1, (-1, self.group))
        normalized = grouped * torch.rsqrt(grouped.square().mean(-1, keepdim=True) + self.eps)
        return (normalized.flatten(-2) * (1.0 + self.weight.float())).to(x.dtype)


class Qwen4GatedResidual(nn.Module):
    def __init__(self, config: Qwen4Config, *, use_combine: bool = True) -> None:
        super().__init__()
        self.hc_count = config.hc_count
        self.hidden_size = config.hidden_size
        width = config.hc_hidden_size
        self.hc_norm = Qwen4RMSNorm(width, config.rms_norm_eps, group=config.hidden_size)
        self.input_mix_weight_down = nn.Linear(width, config.hc_lowrank, bias=False)
        self.input_mix_weight_up = nn.Linear(config.hc_lowrank, width, bias=False)
        self.block_inject_weight = (
            nn.Linear(width, config.hc_count, bias=False) if use_combine else None
        )
        self.projection_weight: Tensor | None = None  # set by fuse_projections
        self.padded_projection: Tensor | None = None  # set by fuse_projections
        self.pdl = decode_pdl()
        # Down-projection counters shared by every HC of one stream (set by materialize_buffers).
        self.decode_counters: Tensor | None = None

    def forward(self, hyper: Tensor) -> tuple[Tensor, Tensor | None]:
        normed = self.hc_norm(hyper)
        mix = F.silu(self.input_mix_weight_down(normed) / self.hc_count)
        mix = torch.sigmoid(self.input_mix_weight_up(mix))
        streams = (self.hc_count, self.hidden_size)
        mixed = (mix.unflatten(-1, streams) * normed.unflatten(-1, streams)).mean(-2)
        if self.block_inject_weight is None:
            return mixed, None
        inject = 2 * torch.sigmoid(self.block_inject_weight(normed) / self.hc_count)
        return mixed, inject

    def fuse_projections(self) -> None:
        """Store ``[input_mix_weight_down; block_inject_weight]`` as one tensor.

        Both ``Linear`` weights become row views of it (no extra memory), so decode
        reads the down and inject projections with one GEMM. The storage carries zero
        rows up to ``pad_projection``'s multiple (``padded_projection``, the prompt
        path's cuBLAS operand); ``projection_weight`` is its leading rows.
        """
        parts = [self.input_mix_weight_down.weight.data]
        if self.block_inject_weight is not None:
            parts.append(self.block_inject_weight.weight.data)
        rows = sum(part.shape[0] for part in parts)
        padded = pad_projection(torch.cat(parts))
        fused = padded[:rows]
        lowrank = self.input_mix_weight_down.out_features
        self.input_mix_weight_down.weight.data = fused[:lowrank]
        if self.block_inject_weight is not None:
            self.block_inject_weight.weight.data = fused[lowrank:]
        self.projection_weight = fused
        self.padded_projection = padded

    def decode(
        self,
        hyper: Tensor,
        pending: tuple[Tensor, Tensor] | None,
        *,
        hyper_out: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, Tensor | None]:
        """``forward`` on [rows, hc * hidden] with the previous block's ``inject`` folded in.

        ``pending`` is ``(output, raw inject logits)`` of the previous block (None
        when nothing is pending). Returns the injected hyper state, the mixed input
        of this block and this block's raw inject logits (None without combine).
        ``hyper_out``: the buffer that receives the injected state (``hyper.inject_norm``).
        """
        projection = self.projection_weight
        if projection is None:
            raise RuntimeError("Qwen4GatedResidual.decode needs fuse_projections() first")
        if hyper.is_cuda and self.decode_counters is None:
            raise RuntimeError("Qwen4GatedResidual.decode on CUDA needs materialize_buffers() first")
        return hyper_decode(
            hyper,
            pending,
            norm_weight=self.hc_norm.weight,
            eps=self.hc_norm.eps,
            streams=self.hc_count,
            projection=projection,
            up_weight=self.input_mix_weight_up.weight,
            pdl=self.pdl,
            counters=self.decode_counters,
            padded_projection=self.padded_projection,
            hyper_out=hyper_out,
        )


def inject(hyper: Tensor, output: Tensor, weights: Tensor) -> Tensor:
    return hyper + (output.unsqueeze(-2) * weights.unsqueeze(-1)).flatten(-2)


class Qwen4NGramEmbedding(nn.Module):
    """Hashed n-gram rows of the (FP8) table, dequantized to BF16 per row."""

    multipliers: Tensor
    head_sizes: Tensor
    head_offsets: Tensor
    table: Tensor
    row_scales: Tensor

    def __init__(self, config: Qwen4Config, ple_index: int) -> None:
        super().__init__()
        self.config = config
        self.eos = config.eos_token_id
        sizes, offsets = ngram_head_sizes(config, ple_index)
        self.total_rows = sum(sizes)
        multiplier = config.make_ngram_vocab_size_divisible_by
        self.padded_rows = math.ceil(self.total_rows / multiplier) * multiplier
        self.head_dim = config.ple_embed_dim // config.ngram_heads
        self.register_buffer(
            "multipliers",
            torch.tensor(
                layer_multipliers(config.vocab_size, config.ngram_size, ple_index, config.seed),
                dtype=torch.long,
            ),
            persistent=False,
        )
        self.register_buffer("head_sizes", torch.tensor(sizes, dtype=torch.long), persistent=False)
        self.register_buffer(
            "head_offsets", torch.tensor(offsets, dtype=torch.long), persistent=False
        )
        # Filled by the loader: [rows, head_dim] table (E4M3 or BF16), FP32 scale
        # per group of ``rows_per_scale`` rows.
        self.register_buffer("table", torch.empty(0), persistent=False)
        self.register_buffer("row_scales", torch.empty(0), persistent=False)
        self.rows_per_scale = 0
        self.table_device_ptr = 0

    @property
    def is_cpu_offloaded(self) -> bool:
        return self.table.numel() > 0 and not self.table.is_cuda and self.table.is_pinned()

    def set_table(self, table: Tensor, *, device_ptr: int | None = None) -> None:
        self.table = table
        if device_ptr is not None:
            self.table_device_ptr = int(device_ptr)
        elif table.numel() > 0 and (table.is_cuda or table.is_pinned()):
            self.table_device_ptr = resolve_table_device_ptr(table)
        else:
            self.table_device_ptr = 0

    def row_ids(self, current: Tensor, previous: Tensor, second: Tensor) -> Tensor:
        m = self.multipliers
        per = self.config.heads_per_ngram
        bigram = torch.bitwise_xor(current * m[0], previous * m[1])
        trigram = torch.bitwise_xor(bigram, second * m[2])
        mixed = torch.cat(
            (bigram.unsqueeze(-1).expand(*bigram.shape, per),
             trigram.unsqueeze(-1).expand(*trigram.shape, per)),
            dim=-1,
        )
        return torch.remainder(mixed, self.head_sizes) + self.head_offsets

    def forward(self, token_ids: Tensor, context: Tensor) -> Tensor:
        current, previous, second = ngram_token_shifts(token_ids.long(), context, self.eos)
        return self.lookup(current, previous, second)

    def lookup(self, current: Tensor, previous: Tensor, second: Tensor) -> Tensor:
        """BF16 embeddings [B, T, ple_embed_dim] of each position's n-gram tokens."""
        if self.config.ngram_size != 3:
            raise ValueError("Qwen4 PLE supports ngram_size 3")
        if current.is_cuda and not self.table.is_cuda:
            if not self.table.is_pinned():
                raise RuntimeError(
                    "Qwen4 PLE table is on CPU without pinned memory; cannot run CUDA UVA lookup"
                )
            device_ptr = self.table_device_ptr or resolve_table_device_ptr(self.table)
            self.table_device_ptr = device_ptr
            return ple_ngram_gather_dequant(
                current,
                previous,
                second,
                table=self.table,
                table_device_ptr=device_ptr,
                row_scales=self.row_scales,
                rows_per_scale=self.rows_per_scale,
                multipliers=self.multipliers,
                head_sizes=self.head_sizes,
                head_offsets=self.head_offsets,
                heads_per_ngram=self.config.heads_per_ngram,
            )
        rows = self.row_ids(current, previous, second)  # [B, T, heads]
        values = self.table[rows].float()
        if self.rows_per_scale:
            values = values * self.row_scales[rows // self.rows_per_scale].unsqueeze(-1)
        return values.to(torch.bfloat16).flatten(-2)


class Qwen4PLELayer(nn.Module):
    def __init__(self, config: Qwen4Config, ple_index: int) -> None:
        super().__init__()
        width = config.hc_hidden_size
        self.config = config
        self.hidden_size = config.hidden_size
        self.ple_embedding = Qwen4NGramEmbedding(config, ple_index)
        self.key_proj = nn.Linear(config.ple_embed_dim, width, bias=False)
        self.value_proj = nn.Linear(config.ple_embed_dim, config.hidden_size, bias=False)
        eps = config.rms_norm_eps
        self.norm_key = Qwen4RMSNorm(width, eps, group=config.hidden_size)
        self.norm_query = Qwen4RMSNorm(width, eps, group=config.hidden_size)
        self.norm_conv = Qwen4RMSNorm(width, eps, group=config.hidden_size)
        self.conv1d = nn.Conv1d(
            width,
            width,
            kernel_size=config.ple_conv_kernel_size,
            groups=width,
            dilation=config.ngram_size,
            bias=False,
        )
        self.kv_proj_weight: Tensor | None = None
        self.pdl = decode_pdl()

    def fuse_projections(self) -> None:
        """Store ``[key_proj; value_proj]`` as one tensor (zero extra memory)."""
        parts = (self.key_proj, self.value_proj)
        fused = torch.cat([part.weight.data for part in parts])
        start = 0
        for part in parts:
            part.weight.data = fused[start : start + part.out_features]
            start += part.out_features
        self.kv_proj_weight = fused

    def decode_step(
        self,
        hyper: Tensor,
        pending: tuple[Tensor, Tensor] | None,
        token_ids: Tensor,
        cache,
        read: tuple[Tensor, Tensor],
        write: tuple[Tensor, Tensor],
    ) -> Tensor:
        """Fused single-token PLE decode: 1 n-gram lookup + 1 merged GEMM + 1 fused Triton kernel."""
        if self.kv_proj_weight is None:
            raise RuntimeError("Qwen4PLELayer.decode_step needs fuse_projections() first")
        emb = self.ple_embedding
        device_ptr = emb.table_device_ptr or resolve_table_device_ptr(emb.table)
        emb.table_device_ptr = device_ptr
        toks = token_ids.long().reshape(-1).contiguous()
        read_slabs, read_slots = read
        write_slabs, write_slots = write
        embeddings = ple_decode_ngram_lookup(
            toks,
            cache.ngram_context,
            read_slabs,
            read_slots,
            eos=emb.eos,
            table=emb.table,
            table_device_ptr=device_ptr,
            row_scales=emb.row_scales,
            rows_per_scale=emb.rows_per_scale,
            multipliers=emb.multipliers,
            head_sizes=emb.head_sizes,
            head_offsets=emb.head_offsets,
            heads_per_ngram=self.config.heads_per_ngram,
            pdl=self.pdl,
        )
        kv = F.linear(embeddings, self.kv_proj_weight)
        return ple_decode_fused(
            hyper,
            pending,
            kv,
            self.norm_key.weight,
            self.norm_query.weight,
            self.norm_conv.weight,
            self.conv1d.weight,
            cache.ple_conv_states,
            read_slabs,
            read_slots,
            write_slabs,
            write_slots,
            eps=self.config.rms_norm_eps,
            streams=self.config.hc_count,
            token_ids=toks,
            ngram_context=cache.ngram_context,
            pdl=self.pdl,
        )

    def forward(
        self,
        hyper: Tensor,
        token_ids: Tensor,
        context: Tensor,
        conv_state: Tensor,
        packing: PackedRows | None = None,
        *,
        prefetched: tuple[Tensor, Tensor] | None = None,
        checkpoint_capture: PrefillCheckpointCapture | None = None,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """hyper [B, T, hc*H]; context [B, 2] int64; conv_state [B, hc*H, 9] BF16.

        With ``packing``, B == 1 holds the packed rows and ``context``/``conv_state``
        hold one entry per row (as do the returned history and state).
        """
        if prefetched is not None:
            embeddings, history = prefetched
        elif packing is None:
            embeddings = self.ple_embedding(token_ids, context)
            history = torch.cat((context, token_ids.long()), dim=1)[:, -context.shape[1] :]
        else:
            current, previous, second, history = packing.ngram_shifts(
                token_ids.long(), context, self.ple_embedding.eos
            )
            embeddings = self.ple_embedding.lookup(current, previous, second)
        gated, gated_normed = self._gated(hyper, embeddings)
        if checkpoint_capture is not None:
            assert packing is not None
            snap_ngram = extract_ngram_tails(token_ids, context, packing, checkpoint_capture.plan)
            snap_conv = extract_conv_tails(
                gated_normed[0], conv_state, packing, checkpoint_capture.plan
            )
            checkpoint_capture.ple = (snap_ngram, snap_conv)
        if packing is None:
            window = torch.cat((conv_state, gated_normed.transpose(1, 2)), dim=-1)
            convolved = F.silu(self.conv1d(window)).transpose(1, 2)
            state = window[..., -conv_state.shape[-1] :]
        elif gated_normed.is_cuda:
            convolved, state = conv_prefill.varlen_causal_conv1d_silu(
                gated_normed,
                conv_state,
                self.conv1d.weight,
                packing.cu_seqlens,
                packing.token_rows,
                dilation=self.config.ngram_size,
                apply_silu=True,
                pdl=False,
            )
        else:
            raw, state = packing.layout(conv_state.shape[-1]).causal_conv(
                gated_normed, conv_state, self.conv1d
            )
            convolved = F.silu(raw)
        return gated.flatten(-2) + convolved, history, state

    def _gated(self, hyper: Tensor, embeddings: Tensor) -> tuple[Tensor, Tensor]:
        """The n-gram value gated by key . query per stream, and its conv input."""
        streams = (self.config.hc_count, self.hidden_size)
        if self.kv_proj_weight is not None:
            width = self.config.hc_hidden_size
            kv = F.linear(embeddings, self.kv_proj_weight)
            key = self.norm_key(kv[..., :width]).unflatten(-1, streams)
            value = kv[..., width:]
        else:
            key = self.norm_key(self.key_proj(embeddings)).unflatten(-1, streams)
            value = self.value_proj(embeddings)
        query = self.norm_query(hyper).unflatten(-1, streams)
        gate = (key * query).sum(-1, keepdim=True) / math.sqrt(self.hidden_size)
        gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign()
        gated = torch.sigmoid(gate) * value.unsqueeze(-2)
        return gated, self.norm_conv(gated.flatten(-2))

    def verify(
        self, hyper: Tensor, token_ids: Tensor, context: Tensor, conv_state: Tensor
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Unpacked ``forward`` over T verified tokens per row, keeping every
        intermediate state: the token history [B, 2 + T] and the convolution window
        [B, hc*H, 9 + T]. The state after token j is ``history[:, j + 1 : j + 3]``
        and ``window[..., j + 1 : j + 10]`` (``indexing.state_after``)."""
        embeddings = self.ple_embedding(token_ids, context)
        gated, gated_normed = self._gated(hyper, embeddings)
        window = torch.cat((conv_state, gated_normed.transpose(1, 2)), dim=-1)
        convolved = F.silu(self.conv1d(window)).transpose(1, 2)
        history = torch.cat((context, token_ids.long()), dim=1)
        return gated.flatten(-2) + convolved, history, window


class Qwen4GatedRMSNorm(nn.Module):
    """Reference ``Qwen4ExpTextRMSNormGated`` with the sigmoid output gate."""

    def __init__(self, dim: int, eps: float) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: Tensor, gate: Tensor) -> Tensor:
        if x.is_cuda:  # one kernel, the same BF16 rounding points as the PyTorch chain below
            return norms.gated_rms_norm(x, gate, self.weight, self.eps)
        if gate.ndim == 3:
            gate = gate.reshape_as(x)
        dtype = x.dtype
        hidden = x.float()
        hidden = hidden * torch.rsqrt(hidden.square().mean(-1, keepdim=True) + self.eps)
        hidden = self.weight * hidden.to(dtype)
        return (hidden * torch.sigmoid(gate.float())).to(dtype)


class Qwen4GatedDeltaNet(nn.Module):
    def __init__(self, config: Qwen4Config) -> None:
        super().__init__()
        self.config = config
        self.conv_dim = config.linear_conv_dim
        hidden = config.hidden_size
        self.in_proj_qkv = nn.Linear(hidden, self.conv_dim, bias=False)
        self.in_proj_z = nn.Linear(hidden, config.linear_value_dim, bias=False)
        self.in_proj_b = nn.Linear(hidden, config.linear_num_value_heads, bias=False)
        self.in_proj_a = nn.Linear(hidden, config.linear_num_value_heads, bias=False)
        self.conv1d = nn.Conv1d(
            self.conv_dim,
            self.conv_dim,
            config.linear_conv_kernel_dim,
            groups=self.conv_dim,
            bias=False,
        )
        self.dt_bias = nn.Parameter(torch.ones(config.linear_num_value_heads))
        self.A_log = nn.Parameter(torch.zeros(config.linear_num_value_heads))
        self.norm = Qwen4GatedRMSNorm(config.linear_value_head_dim, config.rms_norm_eps)
        self.out_proj = nn.Linear(config.linear_value_dim, hidden, bias=False)
        self.in_proj_weight: Tensor | None = None
        self.decode_counters: Tensor | None = None
        self.pdl = decode_pdl()

    def fuse_projections(self) -> None:
        """Store ``[in_proj_qkv; in_proj_z; in_proj_a; in_proj_b]`` as one tensor.

        The four ``Linear`` weights become row views of it (no extra memory), so
        the fused decode reads all four projections with one GEMM.
        """
        parts = (self.in_proj_qkv, self.in_proj_z, self.in_proj_a, self.in_proj_b)
        fused = torch.cat([part.weight.data for part in parts])
        start = 0
        for part in parts:
            part.weight.data = fused[start : start + part.out_features]
            start += part.out_features
        self.in_proj_weight = fused

    def _fused_decode(self, hidden: Tensor, pool: Any, linear_layer: int) -> Tensor:
        from resin_models_cuda.qwen4.gdn_fused import gdn_fused_decode

        if self.in_proj_weight is None:
            raise ValueError("fused Qwen4 GDN decode needs fuse_projections() after loading")
        config = self.config
        batch = hidden.shape[0]
        proj = F.linear(hidden.reshape(batch, -1), self.in_proj_weight)
        core = gdn_fused_decode(
            proj,
            self.conv1d.weight,
            self.A_log,
            self.dt_bias,
            self.norm.weight,
            self.norm.eps,
            pool,
            linear_layer,
            num_key_heads=config.linear_num_key_heads,
            num_value_heads=config.linear_num_value_heads,
            key_dim=config.linear_key_head_dim,
            value_dim=config.linear_value_head_dim,
            counters=self.decode_counters,
        )
        return self.out_proj(core).view(batch, 1, -1)

    def _output(self, core: Tensor, hidden: Tensor, gate: Tensor | None = None) -> Tensor:
        batch, tokens = hidden.shape[:2]
        core = core.reshape(-1, self.config.linear_value_head_dim)
        if gate is None:
            gate_in = self.in_proj_z(hidden).reshape_as(core)
        elif (
            gate.ndim == 3
            and gate.shape[-1] == self.config.linear_value_head_dim
            and core.is_cuda
        ):
            gate_in = gate
        else:
            gate_in = gate.reshape_as(core)
        core = self.norm(core, gate_in).view(batch, tokens, self.config.linear_value_dim)
        return self.out_proj(core)

    def verify_fused(
        self, hidden: Tensor, state_pool: tuple[Any, int], window_out: Tensor
    ) -> Tensor:
        """Fused PDL multi-token verification (RESIN_QWEN4_GDN_FUSED=1): 1 GEMM + 2 Triton kernels + out_proj."""
        from resin_models_cuda.qwen4.gdn_fused import gdn_fused_verify

        if self.in_proj_weight is None:
            raise ValueError("Qwen4 fused GDN verification needs fuse_projections() after loading")
        config = self.config
        pool, linear_layer = state_pool
        proj = F.linear(hidden, self.in_proj_weight)
        core = gdn_fused_verify(
            proj,
            self.conv1d.weight,
            self.A_log,
            self.dt_bias,
            self.norm.weight,
            self.norm.eps,
            pool,
            linear_layer,
            window_out,
            num_key_heads=config.linear_num_key_heads,
            num_value_heads=config.linear_num_value_heads,
            key_dim=config.linear_key_head_dim,
            value_dim=config.linear_value_head_dim,
            counters=self.decode_counters,
        )
        return self.out_proj(core)

    def verify(
        self, hidden: Tensor, convolution: Tensor, state_pool: tuple[Any, int]
    ) -> tuple[Tensor, Tensor]:
        """Speculative verification: T tokens per row ([B, T, H]) from the stored state.

        One GEMM over the fused input projection (``fuse_projections``), then the
        recurrence on the arena (``gdn_decode`` with the pool's pending buffer: the
        state after token one is written, later tokens keep their updates for
        ``gdn_commit``). ``convolution`` [B, C, 3] is the stored window; the returned
        window [B, C, 3 + T] holds the state after every token (after token j:
        ``window[..., j + 1 : j + 4]``)."""
        from resin_models_cuda.qwen3_5.gdn_decode import gdn_decode

        if self.in_proj_weight is None:
            raise ValueError("Qwen4 GDN verification needs fuse_projections() after loading")
        config = self.config
        batch, tokens = hidden.shape[:2]
        pool, linear_layer = state_pool
        heads = config.linear_num_value_heads
        qkv, gate, a, b = F.linear(hidden, self.in_proj_weight).split(
            (self.conv_dim, config.linear_value_dim, heads, heads), dim=-1
        )
        window = torch.cat((convolution, qkv.transpose(1, 2)), dim=-1)
        mixed = F.silu(self.conv1d(window)).transpose(1, 2).contiguous()
        core = gdn_decode(
            mixed,
            a.contiguous(),
            b.contiguous(),
            self.A_log,
            self.dt_bias,
            pool,
            linear_layer,
            num_key_heads=config.linear_num_key_heads,
            num_value_heads=heads,
            key_dim=config.linear_key_head_dim,
            value_dim=config.linear_value_head_dim,
        )
        return self._output(core, hidden, gate.contiguous()), window

    @staticmethod
    def _run_chunk_gdn(
        chunk_fn,
        query: Tensor,
        key: Tensor,
        value: Tensor,
        decay: Tensor,
        beta: Tensor,
        recurrent: Tensor,
        packing: PackedRows,
        checkpoint_capture: PrefillCheckpointCapture | None,
    ) -> tuple[Tensor, Tensor]:
        if checkpoint_capture is None:
            core, final_state = chunk_fn(
                query,
                key,
                value,
                g=decay,
                beta=beta,
                initial_state=recurrent,
                output_final_state=True,
                use_qk_l2norm_in_kernel=True,
                cu_seqlens=packing.cu_seqlens,
            )
            return core, final_state.float()
        plan = checkpoint_capture.plan
        if packing.count == 1:
            p_end = plan.packed_ends[0]
            core1, snap_state = chunk_fn(
                query[:, :p_end],
                key[:, :p_end],
                value[:, :p_end],
                g=decay[:, :p_end],
                beta=beta[:, :p_end],
                initial_state=recurrent,
                output_final_state=True,
                use_qk_l2norm_in_kernel=True,
                cu_seqlens=plan.single_row_cu_prefix,
            )
            snap_state = snap_state.float()
            core2, final_state = chunk_fn(
                query[:, p_end:],
                key[:, p_end:],
                value[:, p_end:],
                g=decay[:, p_end:],
                beta=beta[:, p_end:],
                initial_state=snap_state,
                output_final_state=True,
                use_qk_l2norm_in_kernel=True,
                cu_seqlens=plan.single_row_cu_tail,
            )
            checkpoint_capture.recurrent_layers.append(snap_state)
            return torch.cat((core1, core2), dim=1), final_state.float()
        assert (
            plan.phase1_indices is not None
            and plan.phase1_cu_seqlens is not None
            and plan.phase2_indices is not None
            and plan.phase2_cu_seqlens is not None
        )
        core1, state1 = chunk_fn(
            query.index_select(1, plan.phase1_indices),
            key.index_select(1, plan.phase1_indices),
            value.index_select(1, plan.phase1_indices),
            g=decay.index_select(1, plan.phase1_indices),
            beta=beta.index_select(1, plan.phase1_indices),
            initial_state=recurrent,
            output_final_state=True,
            use_qk_l2norm_in_kernel=True,
            cu_seqlens=plan.phase1_cu_seqlens,
        )
        state1 = state1.float()
        snap_state = state1.index_select(0, plan.split_row_indices)
        core2, state2 = chunk_fn(
            query.index_select(1, plan.phase2_indices),
            key.index_select(1, plan.phase2_indices),
            value.index_select(1, plan.phase2_indices),
            g=decay.index_select(1, plan.phase2_indices),
            beta=beta.index_select(1, plan.phase2_indices),
            initial_state=snap_state,
            output_final_state=True,
            use_qk_l2norm_in_kernel=True,
            cu_seqlens=plan.phase2_cu_seqlens,
        )
        core = torch.empty(
            (1, packing.tokens, *core1.shape[2:]), dtype=core1.dtype, device=core1.device
        )
        core.index_copy_(1, plan.phase1_indices, core1)
        core.index_copy_(1, plan.phase2_indices, core2)
        final_state = state1.clone()
        final_state.index_copy_(0, plan.split_row_indices, state2.float())
        checkpoint_capture.recurrent_layers.append(snap_state)
        return core, final_state

    def forward(
        self,
        hidden: Tensor,
        recurrent: Tensor | None,
        convolution: Tensor | None,
        state_pool: tuple[Any, int] | None = None,
        packing: PackedRows | None = None,
        *,
        checkpoint_capture: PrefillCheckpointCapture | None = None,
    ) -> tuple[Tensor, Tensor | None, Tensor | None]:
        """Decode (``state_pool``) updates the arena in place; a prompt forward takes
        the packed rows (B == 1), one initial state per row, and returns each row's
        final recurrent [N, H, K, V] and convolution [N, C, kernel - 1] state."""
        config = self.config
        batch, tokens = hidden.shape[:2]
        if state_pool is not None:
            # Decode: GDN state and convolution windows update in the arena
            # (Qwen3.5's Triton decode kernels; identical GDN math).
            from resin_models_cuda.qwen3_5.gdn_decode import conv_decode, gdn_decode
            from resin_models_cuda.qwen4.gdn_fused import fused_decode_enabled

            if tokens != 1:
                raise ValueError("pooled Qwen4 GDN decode takes one token per row")
            pool, linear_layer = state_pool
            if fused_decode_enabled():
                return self._fused_decode(hidden, pool, linear_layer), None, None
            mixed = conv_decode(
                self.in_proj_qkv(hidden).reshape(batch, self.conv_dim),
                self.conv1d.weight,
                pool,
                linear_layer,
            )
            core = gdn_decode(
                mixed[:, None].contiguous(),
                self.in_proj_a(hidden).reshape(batch, tokens, -1),
                self.in_proj_b(hidden).reshape(batch, tokens, -1),
                self.A_log,
                self.dt_bias,
                pool,
                linear_layer,
                num_key_heads=config.linear_num_key_heads,
                num_value_heads=config.linear_num_value_heads,
                key_dim=config.linear_key_head_dim,
                value_dim=config.linear_value_head_dim,
            )
            return self._output(core, hidden), None, None
        if recurrent is None or convolution is None or packing is None:
            raise ValueError("Qwen4 GDN prefill needs packed rows and their initial states")
        if batch != 1 or recurrent.shape[0] != packing.count:
            raise ValueError("Qwen4 GDN prefill takes one packed row of tokens")
        from fla.ops.gated_delta_rule import chunk_gated_delta_rule

        if hidden.is_cuda and self.in_proj_weight is not None:
            heads = config.linear_num_value_heads
            proj = F.linear(hidden[0], self.in_proj_weight)
            q_flat, k_flat, v_flat, tail = conv_prefill.varlen_causal_conv1d_silu_qkv(
                proj,
                convolution,
                self.conv1d.weight,
                packing.cu_seqlens,
                packing.token_rows,
                key_dim=config.linear_key_dim,
                val_dim=config.linear_value_dim,
                pdl=self.pdl,
            )
            query = q_flat.view(batch, tokens, config.linear_num_key_heads, config.linear_key_head_dim)
            key = k_flat.view(batch, tokens, config.linear_num_key_heads, config.linear_key_head_dim)
            value = v_flat.view(batch, tokens, heads, config.linear_value_head_dim)
            beta, decay = conv_prefill.gdn_beta_decay(
                proj,
                self.A_log,
                self.dt_bias,
                a_off=self.conv_dim + config.linear_value_dim,
                b_off=self.conv_dim + config.linear_value_dim + heads,
                num_value_heads=heads,
                pdl=self.pdl,
            )
            gate = proj[:, self.conv_dim : self.conv_dim + config.linear_value_dim].view(
                tokens, heads, config.linear_value_head_dim
            )
            if checkpoint_capture is not None:
                checkpoint_capture.conv_layers.append(
                    extract_conv_tails(
                        proj[:, : self.conv_dim], convolution, packing, checkpoint_capture.plan
                    )
                )
            core, recurrent = self._run_chunk_gdn(
                chunk_gated_delta_rule,
                query,
                key,
                value,
                decay,
                beta,
                recurrent,
                packing,
                checkpoint_capture,
            )
            return self._output(core, hidden, gate=gate), recurrent, tail

        qkv = self.in_proj_qkv(hidden)
        if checkpoint_capture is not None:
            checkpoint_capture.conv_layers.append(
                extract_conv_tails(qkv[0], convolution, packing, checkpoint_capture.plan)
            )
        raw, tail = packing.layout(convolution.shape[-1]).causal_conv(
            qkv, convolution, self.conv1d
        )
        mixed = F.silu(raw)
        query, key, value = torch.split(
            mixed, [config.linear_key_dim, config.linear_key_dim, config.linear_value_dim], dim=-1
        )
        query = query.reshape(batch, tokens, config.linear_num_key_heads, -1)
        key = key.reshape(batch, tokens, config.linear_num_key_heads, -1)
        value = value.reshape(batch, tokens, config.linear_num_value_heads, -1)
        beta = self.in_proj_b(hidden).sigmoid()
        decay = -self.A_log.float().exp() * F.softplus(
            self.in_proj_a(hidden).float() + self.dt_bias
        )
        core, recurrent = self._run_chunk_gdn(
            chunk_gated_delta_rule,
            query,
            key,
            value,
            decay,
            beta,
            recurrent,
            packing,
            checkpoint_capture,
        )
        return self._output(core, hidden), recurrent, tail


class Qwen4QSAIndexer(nn.Module):
    def __init__(self, config: Qwen4Config) -> None:
        super().__init__()
        self.index_qk_proj = nn.Linear(
            config.hidden_size,
            (config.indexer_n_heads + 1) * config.indexer_head_dim,
            bias=False,
        )
        self.q_layernorm = Qwen4RMSNorm(config.indexer_head_dim, config.rms_norm_eps)
        self.k_layernorm = Qwen4RMSNorm(config.indexer_head_dim, config.rms_norm_eps)


def _norm_rope(norm: Qwen4RMSNorm, x: Tensor, rotary: tuple[Tensor, Tensor]) -> Tensor:
    """Per-head one-centered RMSNorm then the partial rotary (one kernel on CUDA)."""
    if x.is_cuda:
        return norms.rms_norm_rope(x, norm.weight, norm.eps, *rotary)
    return apply_partial_rotary(norm(x), *rotary)


class Qwen4Attention(nn.Module):
    def __init__(
        self,
        config: Qwen4Config,
        cache_layer: int,
        *,
        cache_group: int = 0,
        storage_shift: int = 0,
    ) -> None:
        super().__init__()
        self.config = config
        self.cache_layer = cache_layer
        self.cache_group = cache_group
        self.storage_shift = storage_shift
        hidden, heads, kv_heads, dim = (
            config.hidden_size,
            config.num_attention_heads,
            config.num_key_value_heads,
            config.head_dim,
        )
        self.q_proj = nn.Linear(hidden, heads * dim * 2, bias=False)
        self.k_proj = nn.Linear(hidden, kv_heads * dim, bias=False)
        self.v_proj = nn.Linear(hidden, kv_heads * dim, bias=False)
        self.o_proj = nn.Linear(heads * dim, hidden, bias=False)
        self.q_norm = Qwen4RMSNorm(dim, config.rms_norm_eps)
        self.k_norm = Qwen4RMSNorm(dim, config.rms_norm_eps)
        self.indexer = Qwen4QSAIndexer(config)
        self.qkv_idx_weight: Tensor | None = None
        self.pdl = decode_pdl()

    def fuse_projections(self) -> None:
        """Store ``[q_proj; k_proj; v_proj; indexer.index_qk_proj]`` as one tensor.

        The four ``Linear`` weights become row views of it (no extra memory), so
        every QSA forward reads all four input projections in one GEMM.
        """
        parts = (self.q_proj, self.k_proj, self.v_proj, self.indexer.index_qk_proj)
        fused = torch.cat([part.weight.data for part in parts])
        start = 0
        for part in parts:
            part.weight.data = fused[start : start + part.out_features]
            start += part.out_features
        self.qkv_idx_weight = fused

    def forward(self, hidden: Tensor, positions: Tensor, cos: Tensor, sin: Tensor, cache, attention) -> Tensor:
        config = self.config
        batch, tokens = hidden.shape[:2]
        heads, dim = config.num_attention_heads, config.head_dim
        kv_heads = config.num_key_value_heads
        index_dim = config.indexer_head_dim
        if self.qkv_idx_weight is not None and hidden.is_cuda and hasattr(cache, "groups") and hasattr(cache, "geometry"):
            fused_out = F.linear(hidden, self.qkv_idx_weight)
            q_end = heads * dim * 2
            gate = fused_out[..., :q_end].view(batch, tokens, heads, 2 * dim)[..., dim:]
            query, index_query = norms.fused_qkv_idx_norm_rope_kv_store(
                fused_out,
                self.q_norm.weight,
                self.k_norm.weight,
                self.indexer.q_layernorm.weight,
                config.rms_norm_eps,
                cos,
                sin,
                positions,
                cache,
                cache_group=self.cache_group,
                cache_layer=self.cache_layer,
                storage_shift=self.storage_shift,
                heads=heads,
                kv_heads=kv_heads,
                head_dim=dim,
                idx_heads=config.indexer_n_heads,
                idx_dim=index_dim,
                pdl=self.pdl,
            )
            output = attention.run_gated(
                self.cache_layer,
                query,
                gate,
                index_query,
                self.indexer.k_layernorm.weight,
                config.rms_norm_eps,
            )
            return self.o_proj(output)
        if self.qkv_idx_weight is not None:
            fused_out = F.linear(hidden, self.qkv_idx_weight)
            q_end = heads * dim * 2
            k_end = q_end + kv_heads * dim
            v_end = k_end + kv_heads * dim
            iq_end = v_end + config.indexer_n_heads * index_dim
            query, gate = fused_out[..., :q_end].view(batch, tokens, heads, 2 * dim).chunk(2, dim=-1)
            key = fused_out[..., q_end:k_end].view(batch, tokens, kv_heads, dim)
            value = fused_out[..., k_end:v_end].view(batch, tokens, kv_heads, dim)
            index_query = fused_out[..., v_end:iq_end].view(
                batch, tokens, config.indexer_n_heads, index_dim
            )
            index_key = fused_out[..., iq_end:]
        else:
            query, gate = self.q_proj(hidden).view(batch, tokens, heads, 2 * dim).chunk(2, dim=-1)
            key = self.k_proj(hidden).view(batch, tokens, kv_heads, dim)
            value = self.v_proj(hidden).view_as(key)
            projected = self.indexer.index_qk_proj(hidden)
            index_query = projected[..., : config.indexer_n_heads * index_dim].reshape(
                batch, tokens, config.indexer_n_heads, index_dim
            )
            index_key = projected[..., config.indexer_n_heads * index_dim :]
        rotary = (cos[:, :, None], sin[:, :, None])
        query = _norm_rope(self.q_norm, query, rotary)
        key = _norm_rope(self.k_norm, key, rotary)
        index_query = _norm_rope(self.indexer.q_layernorm, index_query, rotary)

        physical = positions + self.storage_shift if self.storage_shift else positions
        pages, offsets = cache.kv_page_locations(self.cache_group, self.cache_layer, physical)
        keys_cache, values_cache = cache.kv_tensors(self.cache_group)
        keys_cache[pages, offsets] = key
        values_cache[pages, offsets] = value
        index_locations = (
            cache.index_key_rows(self.cache_layer, physical)
            if self.cache_group == 0
            else cache.index_key_rows(self.cache_layer, physical, group=self.cache_group)
        )
        cache.index_rows[index_locations] = index_key
        output = attention.run_gated(
            self.cache_layer,
            query,
            gate,
            index_query,
            self.indexer.k_layernorm.weight,
            config.rms_norm_eps,
        )
        return self.o_proj(output)


class Qwen4MLP(nn.Module):
    def __init__(self, hidden: int, intermediate: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(hidden, intermediate, bias=False)
        self.up_proj = nn.Linear(hidden, intermediate, bias=False)
        self.down_proj = nn.Linear(intermediate, hidden, bias=False)
        self.gate_up_weight: Tensor | None = None

    def fuse_projections(self) -> None:
        """Store ``[gate_proj; up_proj]`` as one contiguous tensor (after checkpoint loading).

        The two ``Linear`` weights become row views of it (no extra memory and unchanged
        ``state_dict()`` keys), so shared-expert prefill reads both projections in one GEMM.
        """
        parts = (self.gate_proj, self.up_proj)
        fused = torch.cat([part.weight.data for part in parts])
        start = 0
        for part in parts:
            part.weight.data = fused[start : start + part.out_features]
            start += part.out_features
        self.gate_up_weight = fused

    def forward(self, x: Tensor) -> Tensor:
        if self.gate_up_weight is not None:
            gate, up = F.linear(x, self.gate_up_weight).chunk(2, dim=-1)
            return self.down_proj(F.silu(gate) * up)
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class Qwen4Experts(nn.Module):
    """Stacked FP8 block-128 routed experts (loaded from per-expert checkpoint keys)."""

    w13: Tensor
    w13_scale: Tensor
    w2: Tensor
    w2_scale: Tensor

    def __init__(self) -> None:
        super().__init__()
        for name in ("w13", "w13_scale", "w2", "w2_scale"):
            self.register_buffer(name, torch.empty(0), persistent=False)


class Qwen4SparseMoeBlock(nn.Module):
    def __init__(self, config: Qwen4Config) -> None:
        super().__init__()
        self.config = config
        self.gate = nn.Linear(config.hidden_size, config.num_experts, bias=False)
        self.experts = Qwen4Experts()
        self.shared_expert = Qwen4MLP(config.hidden_size, config.shared_expert_intermediate_size)
        self.shared_expert_gate = nn.Linear(config.hidden_size, 1, bias=False)
        # RESIN_QWEN4_MOE_DECODE=fused: blocks of 1..MAX_DECODE_ROWS rows run moe_decode's three kernels.
        self.fused_decode = decode_mode() == "fused"
        if self.fused_decode and not (config.num_experts_per_tok == TOPK and config.norm_topk_prob):
            raise ValueError(
                f"fused MoE decode implements top-{TOPK} with renormalized weights; config has top-"
                f"{config.num_experts_per_tok}, norm_topk_prob={config.norm_topk_prob}"
            )
        # RESIN_QWEN4_MOE_PREFILL=fused: Hopper SM90 TMA+WGMMA prefill MoE pipeline for T > MAX_DECODE_ROWS.
        self.fused_prefill = moe_prefill_mode() == "fused"
        if self.fused_prefill and not (
            config.hidden_size == PREFILL_HIDDEN
            and config.num_experts == PREFILL_EXPERTS
            and config.moe_intermediate_size == PREFILL_INTER
            and config.shared_expert_intermediate_size == PREFILL_INTER
            and config.num_experts_per_tok == TOPK
            and config.norm_topk_prob
        ):
            raise ValueError(
                f"fused MoE prefill requires hidden={PREFILL_HIDDEN}, experts={PREFILL_EXPERTS}, "
                f"inter={PREFILL_INTER}, shared_inter={PREFILL_INTER}, top-{TOPK}, norm_topk_prob=True; "
                f"got hidden={config.hidden_size}, experts={config.num_experts}, "
                f"inter={config.moe_intermediate_size}, shared_inter={config.shared_expert_intermediate_size}, "
                f"top-{config.num_experts_per_tok}, norm_topk_prob={config.norm_topk_prob}"
            )
        self.pdl = decode_pdl()
        self.decode_counters: Tensor | None = None  # set by Qwen4TextModel.materialize_buffers

    def forward(self, hidden: Tensor) -> Tensor:
        flat = hidden.reshape(-1, hidden.shape[-1])
        if self.fused_decode and 1 <= flat.shape[0] <= MAX_DECODE_ROWS:
            if self.decode_counters is None:
                raise RuntimeError("fused MoE decode needs Qwen4TextModel.materialize_buffers() first")
            return moe_decode(
                flat.contiguous(), *block_operands(self), counters=self.decode_counters, pdl=self.pdl
            ).view_as(hidden)
        if self.fused_prefill and flat.is_cuda and flat.shape[0] > MAX_DECODE_ROWS:
            return moe_prefill(
                flat.contiguous(), *block_operands_prefill(self), pdl=self.pdl
            ).view_as(hidden)
        shared = torch.sigmoid(self.shared_expert_gate(flat)) * self.shared_expert(flat)
        probabilities = torch.softmax(self.gate(flat), dim=-1, dtype=torch.float32)
        weights, ids = torch.topk(probabilities, self.config.num_experts_per_tok, dim=-1)
        if self.config.norm_topk_prob:
            weights = weights / weights.sum(-1, keepdim=True)
        experts = self.experts
        # SwiGLU + BF16 round + FP8 group quant in the w13 GEMM epilogue; the routed sum and its add to the gated
        # shared expert in one combine kernel (the same BF16 rounding points as routed + shared).
        return fused_experts_fp8(
            flat, experts.w13, experts.w13_scale, experts.w2, experts.w2_scale, weights, ids, shared
        ).view_as(hidden)


class Qwen4DecoderLayer(nn.Module):
    def __init__(
        self,
        config: Qwen4Config,
        layer: int,
        full_index: int | None,
        ple_index: int | None,
        layer_type: str | None = None,
        *,
        cache_group: int = 0,
        storage_shift: int = 0,
    ) -> None:
        super().__init__()
        self.layer_type = config.layer_types[layer] if layer_type is None else layer_type
        if self.layer_type == "linear_attention":
            self.linear_attn = Qwen4GatedDeltaNet(config)
        else:
            if full_index is None:
                raise ValueError("full-attention layer needs its cache index")
            self.self_attn = Qwen4Attention(
                config, full_index, cache_group=cache_group, storage_shift=storage_shift
            )
        self.mlp = Qwen4SparseMoeBlock(config)
        self.ple = None if ple_index is None else Qwen4PLELayer(config, ple_index)
        self.attn_hyper_connection = Qwen4GatedResidual(config)
        self.mlp_hyper_connection = Qwen4GatedResidual(config)


class Qwen4TextModel(nn.Module):
    inv_freq: Tensor

    def __init__(self, config: Qwen4Config) -> None:
        super().__init__()
        self.config = config
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        full = {layer: index for index, layer in enumerate(config.full_layer_ids)}
        ple = {layer: index for index, layer in enumerate(config.ple_layers)}
        self.layers = nn.ModuleList(
            Qwen4DecoderLayer(config, layer, full.get(layer), ple.get(layer))
            for layer in range(config.num_hidden_layers)
        )
        self.hyper_connection_mixer = Qwen4GatedResidual(config, use_combine=False)
        self.register_buffer("inv_freq", torch.empty(0), persistent=False)
        self.hc_prefill = prefill_mode()
        _LOG.info(
            "qwen4 decode kernels: MoE %s (<= %d rows), PDL %s; prefill HC %s, prefill MoE %s",
            decode_mode(),
            MAX_DECODE_ROWS,
            "on" if decode_pdl() else "off",
            self.hc_prefill,
            moe_prefill_mode(),
        )

    def materialize_buffers(self, device: torch.device) -> None:
        dim = self.config.rotary_dim
        self.inv_freq = 1.0 / (
            self.config.rope_theta
            ** (torch.arange(0, dim, 2, dtype=torch.float32, device=device) / dim)
        )
        # One set of fused-MoE-decode counters for all layers: the blocks run one after another on one stream and
        # each call leaves the counters zero.
        counters = counters_for(device)
        for layer in self.layers:
            layer.mlp.decode_counters = counters
        # Likewise one set of HC down-projection counters for every hyper-connection.
        hyper_counters = hyper_counters_for(device)
        for module in self.modules():
            if isinstance(module, Qwen4GatedResidual):
                module.decode_counters = hyper_counters
        # One set of V-tiled GDN recurrence counters shared across all linear-attention layers.
        gdn_counters = gdn_counters_for(device)
        for module in self.modules():
            if isinstance(module, Qwen4GatedDeltaNet):
                module.decode_counters = gdn_counters

    def fuse_hyper_projections(self) -> None:
        """Give every hyper-connection, GDN, QSA attention, PLE and shared-expert MLP block its merged projection (after loading)."""
        for module in self.modules():
            if isinstance(
                module,
                (Qwen4GatedResidual, Qwen4GatedDeltaNet, Qwen4Attention, Qwen4PLELayer, Qwen4MLP),
            ):
                module.fuse_projections()

    def rotary(self, positions: Tensor, dtype: torch.dtype) -> tuple[Tensor, Tensor]:
        frequencies = positions.float().unsqueeze(-1) * self.inv_freq
        embedded = torch.cat((frequencies, frequencies), dim=-1)
        return embedded.cos().to(dtype), embedded.sin().to(dtype)

    def _start_ple_prefetch(
        self,
        token_ids: Tensor,
        ple_states: tuple[Tensor, Tensor],
        packing: PackedRows,
    ) -> tuple[int, Tensor, Tensor, tuple[Tensor, Tensor, Tensor]] | None:
        """Overlap the first CPU-offloaded PLE table lookup on a side stream while earlier layers run."""
        if not token_ids.is_cuda or torch.cuda.is_current_stream_capturing():
            return None
        ple_index = next(
            (i for i, layer in enumerate(self.layers) if isinstance(layer.ple, Qwen4PLELayer)),
            None,
        )
        if ple_index is None or ple_index == 0:
            return None
        emb = self.layers[ple_index].ple.ple_embedding
        if not emb.is_cpu_offloaded:
            return None
        stream = getattr(self, "_ple_stream", None)
        if stream is None or stream.device != token_ids.device:
            stream = torch.cuda.Stream(device=token_ids.device)
            self._ple_stream = stream
            self._ple_ready = torch.cuda.Event()
            self._ple_done = torch.cuda.Event()
        main_stream = torch.cuda.current_stream(token_ids.device)
        current, previous, second, history = packing.ngram_shifts(
            token_ids.long(), ple_states[0], emb.eos
        )
        self._ple_ready.record(main_stream)
        current.record_stream(stream)
        previous.record_stream(stream)
        second.record_stream(stream)
        with torch.cuda.stream(stream):
            stream.wait_event(self._ple_ready)
            embeddings = emb.lookup(current, previous, second)
            self._ple_done.record(stream)
        return ple_index, embeddings, history, (current, previous, second)

    def _finish_ple_prefetch(
        self,
        prefetch: tuple[int, Tensor, Tensor, tuple[Tensor, Tensor, Tensor]],
        device: torch.device,
    ) -> tuple[Tensor, Tensor]:
        _, embeddings, history, _ = prefetch
        main_stream = torch.cuda.current_stream(device)
        main_stream.wait_event(self._ple_done)
        embeddings.record_stream(main_stream)
        return embeddings, history

    def forward(
        self,
        token_ids: Tensor,
        positions: Tensor,
        *,
        cache,
        attention,
        recurrent_states: Tensor | None = None,
        convolution_states: Tensor | None = None,
        ple_states: tuple[Tensor, Tensor] | None = None,
        recurrent_pool=None,
        packing: PackedRows | None = None,
        prefill_region: Callable[[int, Tensor, Tensor, Tensor], tuple[Tensor, Tensor, Tensor]]
        | None = None,
        checkpoint_capture: PrefillCheckpointCapture | None = None,
    ) -> tuple[
        Tensor, Tensor | None, Tensor | None, tuple[Tensor, Tensor] | None, Tensor | None
    ]:
        """Prefill reads every prompt row in one packed forward (token_ids and
        positions [1, T], ``packing`` the row boundaries), takes one initial state
        per row and returns each row's final states, plus the pre-final-mixer multi
        stream [1, T, hc*H] (the MTP drafter's input); decode (``recurrent_pool``)
        reads and writes every state in the arena. ``prefill_region`` (fused HC
        prefill only) runs ``prefill_layer_region``'s spans, e.g. as CUDA graphs."""
        if prefill_region is not None and (recurrent_pool is not None or self.hc_prefill != "fused"):
            raise ValueError("prefill_region needs a prompt forward with RESIN_QWEN4_HC_PREFILL=fused")
        if recurrent_pool is not None:
            hidden = self._decode(token_ids, positions, cache, attention, recurrent_pool)
            return hidden, None, None, None, None
        config = self.config
        if recurrent_states is None or convolution_states is None or ple_states is None:
            raise ValueError("Qwen4 prefill needs explicit recurrent, convolution and PLE states")
        if packing is None or token_ids.shape != (1, packing.tokens):
            raise ValueError("Qwen4 prefill takes the packed rows' tokens as [1, T]")
        hyper = self.embed_tokens(token_ids).repeat(1, 1, config.hc_count)
        cos, sin = self.rotary(positions, hyper.dtype)
        if self.hc_prefill == "fused":
            return self._prefill_fused(
                hyper, token_ids, positions, cos, sin, cache, attention,
                recurrent_states, convolution_states, ple_states, packing,
                self.prefill_layer_region if prefill_region is None else prefill_region,
                checkpoint_capture=checkpoint_capture,
            )
        ple_out = None
        ple_prefetch = self._start_ple_prefetch(token_ids, ple_states, packing)
        recurrent_out, convolution_out = [], []
        linear_index = 0
        for index, layer in enumerate(self.layers):
            if layer.ple is not None:
                context, conv_state = ple_states
                if ple_prefetch is not None and ple_prefetch[0] == index:
                    prefetched = self._finish_ple_prefetch(ple_prefetch, token_ids.device)
                    ple_prefetch = None
                    added, context, conv_state = layer.ple(
                        hyper,
                        token_ids,
                        context,
                        conv_state,
                        packing,
                        prefetched=prefetched,
                        checkpoint_capture=checkpoint_capture,
                    )
                else:
                    added, context, conv_state = layer.ple(
                        hyper,
                        token_ids,
                        context,
                        conv_state,
                        packing,
                        checkpoint_capture=checkpoint_capture,
                    )
                hyper = hyper + added
                ple_out = (context, conv_state)
            mixed, weights = layer.attn_hyper_connection(hyper)
            if layer.layer_type == "linear_attention":
                output, recurrent, convolution = layer.linear_attn(
                    mixed,
                    recurrent_states[:, linear_index],
                    convolution_states[:, linear_index],
                    packing=packing,
                    checkpoint_capture=checkpoint_capture,
                )
                recurrent_out.append(recurrent)
                convolution_out.append(convolution)
                linear_index += 1
            else:
                output = layer.self_attn(mixed, positions, cos, sin, cache, attention)
            hyper = inject(hyper, output, weights)
            mixed, weights = layer.mlp_hyper_connection(hyper)
            hyper = inject(hyper, layer.mlp(mixed), weights)
        hidden, _ = self.hyper_connection_mixer(hyper)
        if checkpoint_capture is not None:
            checkpoint_capture.multi = hyper[0].index_select(0, checkpoint_capture.plan.last_tokens)
        return (
            hidden,
            torch.stack(recurrent_out, dim=1),
            torch.stack(convolution_out, dim=1),
            ple_out,
            hyper,
        )

    def _prefill_fused(
        self,
        hyper: Tensor,
        token_ids: Tensor,
        positions: Tensor,
        cos: Tensor,
        sin: Tensor,
        cache,
        attention,
        recurrent_states: Tensor,
        convolution_states: Tensor,
        ple_states: tuple[Tensor, Tensor],
        packing: PackedRows,
        region: Callable[[int, Tensor, Tensor, Tensor], tuple[Tensor, Tensor, Tensor]],
        *,
        checkpoint_capture: PrefillCheckpointCapture | None = None,
    ) -> tuple[Tensor, Tensor, Tensor, tuple[Tensor, Tensor] | None, Tensor]:
        """``forward``'s prompt path with every hyper-connection fused (RESIN_QWEN4_HC_PREFILL=fused): the
        hyper state is [T, hc*H] and each block's gated residual add is carried as ``pending`` into the next
        hyper-connection's norm kernel, as ``_decode`` does (``Qwen4GatedResidual.decode`` on T rows).

        Each layer runs its attention eagerly, then ``region`` (``prefill_layer_region`` or a CUDA graph of
        it) from the attention output to the next attention's input; layer 0's attention hyper-connection,
        the PLE layers' (after flushing the pending inject) and the final mixer run here."""
        config = self.config
        tokens = hyper.shape[1]
        hyper = hyper.view(tokens, -1)
        pending: tuple[Tensor, Tensor] | None = None
        # The next attention's input and inject logits when the previous region ran its hyper-connection.
        mixed: Tensor | None = None
        logits: Tensor | None = None
        ple_out = None
        ple_prefetch = self._start_ple_prefetch(token_ids, ple_states, packing)
        recurrent_out, convolution_out = [], []
        linear_index = 0
        for index, layer in enumerate(self.layers):
            if mixed is None:
                if layer.ple is not None:
                    if pending is not None:
                        hyper = apply_pending(hyper, pending, config.hc_count)
                        pending = None
                    context, conv_state = ple_states
                    if ple_prefetch is not None and ple_prefetch[0] == index:
                        prefetched = self._finish_ple_prefetch(ple_prefetch, token_ids.device)
                        ple_prefetch = None
                        added, context, conv_state = layer.ple(
                            hyper[None],
                            token_ids,
                            context,
                            conv_state,
                            packing,
                            prefetched=prefetched,
                            checkpoint_capture=checkpoint_capture,
                        )
                    else:
                        added, context, conv_state = layer.ple(
                            hyper[None],
                            token_ids,
                            context,
                            conv_state,
                            packing,
                            checkpoint_capture=checkpoint_capture,
                        )
                    hyper = hyper + added[0]
                    ple_out = (context, conv_state)
                hyper, mixed, logits = layer.attn_hyper_connection.decode(hyper, pending)
                pending = None
            if layer.layer_type == "linear_attention":
                output, recurrent, convolution = layer.linear_attn(
                    mixed[None],
                    recurrent_states[:, linear_index],
                    convolution_states[:, linear_index],
                    packing=packing,
                    checkpoint_capture=checkpoint_capture,
                )
                recurrent_out.append(recurrent)
                convolution_out.append(convolution)
                linear_index += 1
            else:
                output = layer.self_attn(mixed[None], positions, cos, sin, cache, attention)
            assert logits is not None
            hyper, block, logits = region(index, hyper, output.reshape(tokens, -1).contiguous(), logits)
            if self.region_chains(index):
                mixed = block
            else:
                mixed, pending = None, (block, logits)
        multi, hidden, _ = self.hyper_connection_mixer.decode(hyper, pending)
        if checkpoint_capture is not None:
            checkpoint_capture.multi = multi.index_select(0, checkpoint_capture.plan.last_tokens)
        return (
            hidden[None],
            torch.stack(recurrent_out, dim=1),
            torch.stack(convolution_out, dim=1),
            ple_out,
            multi[None],
        )

    def region_chains(self, index: int) -> bool:
        """Whether layer ``index``'s prompt region ends in layer ``index + 1``'s attention hyper-connection
        (False before a PLE layer, which needs the injected state first, and after the last layer)."""
        return index + 1 < len(self.layers) and self.layers[index + 1].ple is None

    def prefill_layer_region(
        self,
        index: int,
        hyper: Tensor,
        attention_output: Tensor,
        attention_logits: Tensor,
        *,
        hyper_out: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Layer ``index``'s prompt work between its attention and the next attention: the MoE
        hyper-connection with the attention output's inject folded in, the MoE, and (``region_chains``)
        layer ``index + 1``'s attention hyper-connection with the MoE output's inject folded in.

        ``hyper`` [T, hc*H], ``attention_output`` [T, H] (contiguous), ``attention_logits`` [T, hc] (its
        raw inject logits). Returns (hyper, next attention input, its inject logits) when the region chains,
        else (hyper, MoE output, its inject logits): the pending inject for a PLE layer or the final mixer.
        Row-wise and free of host reads, so a CUDA graph of it can replay on padded rows. ``hyper_out``
        receives the returned hyper state."""
        layers = self.layers
        tokens = hyper.shape[0]
        chains = self.region_chains(index)
        hyper, mixed, logits = layers[index].mlp_hyper_connection.decode(
            hyper, (attention_output, attention_logits), hyper_out=None if chains else hyper_out
        )
        assert logits is not None
        block = layers[index].mlp(mixed[None]).reshape(tokens, -1).contiguous()
        if not chains:
            return hyper, block, logits
        hyper, mixed, logits = layers[index + 1].attn_hyper_connection.decode(
            hyper, (block, logits), hyper_out=hyper_out
        )
        assert logits is not None
        return hyper, mixed, logits

    def verify(
        self,
        token_ids: Tensor,
        positions: Tensor,
        cache,
        attention,
        recurrent_pool,
    ) -> tuple[Tensor, Tensor, Tensor, tuple[Tensor, Tensor]]:
        """Speculative verification: T tokens per row ([B, T] ids and positions).

        ``_decode``'s kernels on B * T rows (fused hyper-connections, MoE, QSA with
        one query per verified token), the GDN recurrence through the pool's pending
        buffer, and no per-row state written besides the GDN state after token one:
        the caller commits the accepted prefix. Returns the final hidden [B, T, H],
        the multi stream [B, T, hc*H], the GDN convolution windows [B, L, C, 3 + T]
        and the PLE (token history [B, 2 + T], convolution window [B, hc*H, 9 + T]).
        """
        from resin_models_cuda.qwen4.gdn_fused import fused_decode_enabled

        config = self.config
        rows, tokens = token_ids.shape
        flat = rows * tokens
        hyper = self.embed_tokens(token_ids.reshape(flat)).repeat(1, config.hc_count)
        cos, sin = self.rotary(positions, hyper.dtype)
        read = cache.state_slots((positions[:, 0] - 1).clamp_min(0))
        use_fused_gdn = (
            hyper.is_cuda
            and fused_decode_enabled()
            and getattr(recurrent_pool, "convolution_states", None) is not None
            and getattr(recurrent_pool, "convolution_source", None) is not None
        )
        if use_fused_gdn:
            conv_windows: Tensor | None = torch.empty(
                (
                    rows,
                    config.linear_layer_count,
                    config.linear_conv_dim,
                    config.linear_conv_kernel_dim - 1 + tokens,
                ),
                dtype=hyper.dtype,
                device=hyper.device,
            )
            convolution = None
            windows = None
        else:
            conv_windows = None
            convolution = cache.convolution_states[read]
            windows = []
        pending: tuple[Tensor, Tensor] | None = None
        ple_state: tuple[Tensor, Tensor] | None = None
        linear_index = 0
        for layer in self.layers:
            if layer.ple is not None:
                if pending is not None:
                    hyper = apply_pending(hyper, pending, config.hc_count)
                    pending = None
                added, history, window = layer.ple.verify(
                    hyper.view(rows, tokens, -1),
                    token_ids,
                    cache.ngram_context[read],
                    cache.ple_conv_states[read][:, 0],
                )
                hyper = hyper + added.reshape(flat, -1)
                ple_state = (history, window)
            hyper, mixed, logits = layer.attn_hyper_connection.decode(hyper, pending)
            if layer.layer_type == "linear_attention":
                if conv_windows is not None:
                    output = layer.linear_attn.verify_fused(
                        mixed.view(rows, tokens, -1),
                        (recurrent_pool, linear_index),
                        conv_windows[:, linear_index],
                    )
                else:
                    assert convolution is not None and windows is not None
                    output, window = layer.linear_attn.verify(
                        mixed.view(rows, tokens, -1),
                        convolution[:, linear_index],
                        (recurrent_pool, linear_index),
                    )
                    windows.append(window)
                linear_index += 1
            else:
                output = layer.self_attn(
                    mixed.view(rows, tokens, -1), positions, cos, sin, cache, attention
                )
            assert logits is not None
            pending = (output.reshape(flat, -1), logits)
            hyper, mixed, logits = layer.mlp_hyper_connection.decode(hyper, pending)
            assert logits is not None
            pending = (layer.mlp(mixed[:, None]).reshape(flat, -1), logits)
        multi, hidden, _ = self.hyper_connection_mixer.decode(hyper, pending)
        if ple_state is None:
            raise RuntimeError("Qwen4 verification needs the PLE layer's state")
        return (
            hidden.view(rows, tokens, -1),
            multi.view(rows, tokens, -1),
            conv_windows if conv_windows is not None else torch.stack(windows, dim=1),
            ple_state,
        )

    def _decode(self, token_ids: Tensor, positions: Tensor, cache, attention, recurrent_pool) -> Tensor:
        """One token per row; every state is read from and written to the arena.

        Same math as the prompt path, with each hyper-connection fused
        (``Qwen4GatedResidual.decode``): a block's gated residual add is carried as
        ``pending`` and applied by the next hyper-connection's norm kernel.
        Returns the final hidden state [rows, 1, hidden].
        """
        config = self.config
        rows, tokens = token_ids.shape
        if tokens != 1:
            raise ValueError("Qwen4 decode takes one token per row")
        hyper = self.embed_tokens(token_ids[:, 0]).repeat(1, config.hc_count)
        cos, sin = self.rotary(positions, hyper.dtype)
        read = cache.state_slots((positions[:, 0] - 1).clamp_min(0))
        write = cache.state_slots(positions[:, 0])
        pending: tuple[Tensor, Tensor] | None = None
        linear_index = 0
        for layer in self.layers:
            if layer.ple is not None:
                if (
                    hyper.is_cuda
                    and layer.ple.kv_proj_weight is not None
                    and hasattr(cache, "ple_conv_states")
                    and cache.ple_conv_states.shape[2] == 1
                    and layer.ple.ple_embedding.table.numel() > 0
                ):
                    hyper = layer.ple.decode_step(hyper, pending, token_ids[:, 0], cache, read, write)
                    pending = None
                else:
                    if pending is not None:
                        hyper = apply_pending(hyper, pending, config.hc_count)
                        pending = None
                    context = cache.ngram_context[read]
                    conv_state = cache.ple_conv_states[read][:, 0]
                    added, context, conv_state = layer.ple(
                        hyper[:, None], token_ids, context, conv_state
                    )
                    hyper = hyper + added[:, 0]
                    cache.ngram_context[write] = context
                    cache.ple_conv_states[write] = conv_state[:, None]
            hyper, mixed, logits = layer.attn_hyper_connection.decode(hyper, pending)
            if layer.layer_type == "linear_attention":
                output, _, _ = layer.linear_attn(
                    mixed[:, None], None, None, (recurrent_pool, linear_index)
                )
                linear_index += 1
            else:
                output = layer.self_attn(mixed[:, None], positions, cos, sin, cache, attention)
            assert logits is not None
            pending = (output.reshape(rows, -1), logits)
            hyper, mixed, logits = layer.mlp_hyper_connection.decode(hyper, pending)
            assert logits is not None
            pending = (layer.mlp(mixed[:, None]).reshape(rows, -1), logits)
        multi, hidden, _ = self.hyper_connection_mixer.decode(hyper, pending)
        if cache.geometry.include_mtp:
            cache.target_hidden_states[write] = multi
        return hidden[:, None]


class Qwen4MTP(nn.Module):
    """The checkpoint's multi-token predictor (``mtp.*``), as the speculative drafter.

    Reference: vLLM ``Qwen4ExpMultiTokenPredictor`` (residual_linear_shared fusion).
    ``fc_embedding(norm(embedding))`` is added to every stream of
    ``fc_hidden(norm(multi))`` (the norm over the whole hc*H width, ``fc_hidden``
    shared by the streams), then one QSA full-attention decoder layer with MoE and
    hyper-connections (no PLE), then the final mixer. Returns the mixed hidden
    [B, T, H] for the shared LM head and the pre-mixer multi stream [B, T, hc*H]
    that seeds the next draft step. Its KV lives in ``MTP_GROUP`` (layer 0, shifted
    by +1 physical token so prefix checkpoints never share a writable slot).
    """

    def __init__(
        self,
        config: Qwen4Config,
        cache_layer: int = 0,
        *,
        cache_group: int = 2,
        storage_shift: int = 1,
    ) -> None:
        super().__init__()
        hidden, width, eps = config.hidden_size, config.hc_hidden_size, config.rms_norm_eps
        self.config = config
        self.fc_embedding = nn.Linear(hidden, hidden, bias=False)
        self.fc_hidden = nn.Linear(hidden, hidden, bias=False)
        self.pre_fc_norm_embedding = Qwen4RMSNorm(hidden, eps)
        self.pre_fc_norm_hidden = Qwen4RMSNorm(width, eps)
        self.layers = nn.ModuleList(
            [
                Qwen4DecoderLayer(
                    config,
                    0,
                    cache_layer,
                    None,
                    layer_type="full_attention",
                    cache_group=cache_group,
                    storage_shift=storage_shift,
                )
            ]
        )
        self.hyper_connection_mixer = Qwen4GatedResidual(config, use_combine=False)

    def fuse_hyper_projections(self) -> None:
        for module in self.modules():
            if isinstance(module, (Qwen4GatedResidual, Qwen4Attention, Qwen4MLP)):
                module.fuse_projections()

    def share_decode_counters(self, target: Qwen4TextModel) -> None:
        """Use the target's fused-MoE-decode and HC down-projection counters (after its ``materialize_buffers``):
        the drafter's MoE runs on the same stream between target blocks, and every
        call leaves the counters zero."""
        counters = target.layers[0].mlp.decode_counters
        for layer in self.layers:
            layer.mlp.decode_counters = counters
        hyper_counters = target.hyper_connection_mixer.decode_counters
        for module in self.modules():
            if isinstance(module, Qwen4GatedResidual):
                module.decode_counters = hyper_counters

    def forward(
        self,
        embeddings: Tensor,
        multi: Tensor,
        positions: Tensor,
        cos: Tensor,
        sin: Tensor,
        cache,
        attention,
    ) -> tuple[Tensor, Tensor]:
        """embeddings [B, T, H] of the next tokens; multi [B, T, hc*H] at ``positions`` [B, T]."""
        config = self.config
        rows, tokens = positions.shape
        flat = rows * tokens
        streams = (config.hc_count, config.hidden_size)
        embedded = self.fc_embedding(self.pre_fc_norm_embedding(embeddings))
        branches = self.fc_hidden(self.pre_fc_norm_hidden(multi).unflatten(-1, streams))
        hyper = (embedded.unsqueeze(-2) + branches).reshape(flat, -1)
        layer = self.layers[0]
        hyper, mixed, logits = layer.attn_hyper_connection.decode(hyper, None)
        output = layer.self_attn(
            mixed.view(rows, tokens, -1), positions, cos, sin, cache, attention
        )
        assert logits is not None
        pending = (output.reshape(flat, -1), logits)
        hyper, mixed, logits = layer.mlp_hyper_connection.decode(hyper, pending)
        assert logits is not None
        pending = (layer.mlp(mixed[:, None]).reshape(flat, -1), logits)
        multi_out, hidden, _ = self.hyper_connection_mixer.decode(hyper, pending)
        return hidden.view(rows, tokens, -1), multi_out.view(rows, tokens, -1)


class _Backbone(nn.Module):
    def __init__(self, config: Qwen4Config) -> None:
        super().__init__()
        self.language_model = Qwen4TextModel(config)


class Qwen4ForCausalLM(nn.Module):
    def __init__(self, config: Qwen4Config, *, include_mtp: bool = False) -> None:
        super().__init__()
        self.config = config
        self.model = _Backbone(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        # Checkpoint keys ``mtp.*`` land here; its KV lives in MTP_GROUP (layer 0, shift +1).
        self.mtp = Qwen4MTP(config) if include_mtp else None

    @property
    def language_model(self) -> Qwen4TextModel:
        return self.model.language_model

    def logits(self, hidden: Tensor) -> Tensor:
        return self.lm_head(hidden)


__all__ = [
    "Qwen4ForCausalLM",
    "Qwen4MTP",
    "Qwen4TextModel",
    "layer_multipliers",
    "ngram_head_sizes",
    "ngram_token_shifts",
]
