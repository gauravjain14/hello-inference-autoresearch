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

from resin_models_cuda.qwen4 import norms
from resin_models_cuda.qwen4.attention import apply_partial_rotary, rms_norm_one_centered
from resin_models_cuda.qwen4.config import Qwen4Config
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
from resin_models_cuda.qwen4.packing import InteriorCheckpoints, PackedRows
from resin_models_cuda.qwen4.pdl import decode_pdl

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
        self.ple_index = ple_index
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

    def forward(
        self,
        hyper: Tensor,
        token_ids: Tensor,
        context: Tensor,
        conv_state: Tensor,
        packing: PackedRows | None = None,
        *,
        interior_checkpoints: InteriorCheckpoints | None = None,
        cache=None,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """hyper [B, T, hc*H]; context [B, 2] int64; conv_state [B, hc*H, 9] BF16.

        With ``packing``, B == 1 holds the packed rows and ``context``/``conv_state``
        hold one entry per row (as do the returned history and state).
        """
        if packing is None:
            embeddings = self.ple_embedding(token_ids, context)
            history = torch.cat((context, token_ids.long()), dim=1)[:, -context.shape[1] :]
        elif interior_checkpoints is not None:
            current, previous, second, history, ckpt_history = packing.ngram_shifts(
                token_ids.long(),
                context,
                self.ple_embedding.eos,
                checkpoint_index=interior_checkpoints.state_index(context.shape[1]),
                checkpoint_count=interior_checkpoints.count,
            )
            dest_slabs, dest_slots = interior_checkpoints.dest
            cache.ngram_context[dest_slabs, dest_slots] = ckpt_history
            embeddings = self.ple_embedding.lookup(current, previous, second)
        else:
            current, previous, second, history = packing.ngram_shifts(
                token_ids.long(), context, self.ple_embedding.eos
            )
            embeddings = self.ple_embedding.lookup(current, previous, second)
        gated, gated_normed = self._gated(hyper, embeddings)
        if packing is None:
            window = torch.cat((conv_state, gated_normed.transpose(1, 2)), dim=-1)
            convolved = F.silu(self.conv1d(window)).transpose(1, 2)
            state = window[..., -conv_state.shape[-1] :]
        elif interior_checkpoints is not None:
            raw, state, ckpt_conv = packing.layout(conv_state.shape[-1]).causal_conv(
                gated_normed,
                conv_state,
                self.conv1d,
                checkpoint_index=interior_checkpoints.state_index(conv_state.shape[-1]),
                checkpoint_count=interior_checkpoints.count,
            )
            dest_slabs, dest_slots = interior_checkpoints.dest
            cache.ple_conv_states[dest_slabs, dest_slots, self.ple_index] = ckpt_conv
            convolved = F.silu(raw)
        else:
            raw, state = packing.layout(conv_state.shape[-1]).causal_conv(
                gated_normed, conv_state, self.conv1d
            )
            convolved = F.silu(raw)
        return gated.flatten(-2) + convolved, history, state

    def _gated(self, hyper: Tensor, embeddings: Tensor) -> tuple[Tensor, Tensor]:
        """The n-gram value gated by key . query per stream, and its conv input."""
        streams = (self.config.hc_count, self.hidden_size)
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
        )
        return self.out_proj(core).view(batch, 1, -1)

    def _output(self, core: Tensor, hidden: Tensor, gate: Tensor | None = None) -> Tensor:
        batch, tokens = hidden.shape[:2]
        core = core.reshape(-1, self.config.linear_value_head_dim)
        gate = (self.in_proj_z(hidden) if gate is None else gate).reshape_as(core)
        core = self.norm(core, gate).view(batch, tokens, self.config.linear_value_dim)
        return self.out_proj(core)

    def verify(
        self,
        hidden: Tensor,
        convolution: Tensor | None,
        state_pool: tuple[Any, int],
        *,
        conv_pending: Tensor | None = None,
    ) -> tuple[Tensor, Tensor | None]:
        """Speculative verification: T tokens per row ([B, T, H]) from the stored state.

        One GEMM over the fused input projection (``fuse_projections``), then either
        the fused Triton verify kernels (``gdn_fused_verify`` when ``conv_pending``
        is supplied, writing raw qkv into ``conv_pending`` for ``gdn_verify_commit``)
        or the unfused conv1d + ``gdn_decode`` path returning the [B, C, 3 + T]
        window."""
        from resin_models_cuda.qwen3_5.gdn_decode import gdn_decode

        if self.in_proj_weight is None:
            raise ValueError("Qwen4 GDN verification needs fuse_projections() after loading")
        config = self.config
        batch, tokens = hidden.shape[:2]
        pool, linear_layer = state_pool
        heads = config.linear_num_value_heads
        if conv_pending is not None:
            from resin_models_cuda.qwen4.gdn_fused import gdn_fused_verify

            proj = F.linear(hidden.reshape(batch * tokens, -1), self.in_proj_weight)
            core = gdn_fused_verify(
                proj,
                self.conv1d.weight,
                self.A_log,
                self.dt_bias,
                self.norm.weight,
                self.norm.eps,
                pool,
                linear_layer,
                conv_pending,
                batch=batch,
                tokens=tokens,
                num_key_heads=config.linear_num_key_heads,
                num_value_heads=heads,
                key_dim=config.linear_key_head_dim,
                value_dim=config.linear_value_head_dim,
            )
            return self.out_proj(core), None
        if convolution is None:
            raise ValueError("unfused Qwen4 GDN verification needs the stored convolution window")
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

    def forward(
        self,
        hidden: Tensor,
        recurrent: Tensor | None,
        convolution: Tensor | None,
        state_pool: tuple[Any, int] | None = None,
        packing: PackedRows | None = None,
        *,
        interior_checkpoints: InteriorCheckpoints | None = None,
        cache=None,
        linear_layer: int | None = None,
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
        from resin_models_cuda.qwen4.gdn_prefill import (
            SMALL_PREFILL_MAX_LEN,
            gdn_varlen_chunk,
            gdn_varlen_conv_silu,
            gdn_varlen_recurrent,
            prefill_mode as gdn_prefill_mode,
        )

        single_pass = gdn_prefill_mode() == "single_pass"
        use_pdl = decode_pdl() if hidden.is_cuda else False

        def scan(q, k, v, g, b, init_state, cu_seqlens, max_len: int):
            if q.is_cuda and max_len <= SMALL_PREFILL_MAX_LEN:
                return gdn_varlen_recurrent(q, k, v, g, b, init_state, cu_seqlens, pdl=use_pdl)
            from fla.ops.gated_delta_rule import chunk_gated_delta_rule

            return chunk_gated_delta_rule(
                q,
                k,
                v,
                g=g,
                beta=b,
                initial_state=init_state,
                output_final_state=True,
                use_qk_l2norm_in_kernel=True,
                cu_seqlens=cu_seqlens,
            )

        if single_pass:
            if interior_checkpoints is not None:
                assert cache is not None and linear_layer is not None
                mixed, tail, ckpt_conv = gdn_varlen_conv_silu(
                    self.in_proj_qkv(hidden),
                    convolution,
                    self.conv1d.weight,
                    packing.cu_seqlens,
                    packing.max_row_len,
                    ckpt_offsets=interior_checkpoints.row_ckpt_offsets,
                    ckpt_map=interior_checkpoints.row_ckpt_map,
                    ckpt_count=interior_checkpoints.count,
                    pdl=use_pdl,
                )
                assert ckpt_conv is not None
                dest_slabs, dest_slots = interior_checkpoints.dest
                cache.convolution_states[dest_slabs, dest_slots, linear_layer] = ckpt_conv
            else:
                mixed, tail, _ = gdn_varlen_conv_silu(
                    self.in_proj_qkv(hidden),
                    convolution,
                    self.conv1d.weight,
                    packing.cu_seqlens,
                    packing.max_row_len,
                    pdl=use_pdl,
                )
        else:
            if interior_checkpoints is not None:
                assert cache is not None and linear_layer is not None
                raw, tail, ckpt_conv = packing.layout(convolution.shape[-1]).causal_conv(
                    self.in_proj_qkv(hidden),
                    convolution,
                    self.conv1d,
                    checkpoint_index=interior_checkpoints.state_index(convolution.shape[-1]),
                    checkpoint_count=interior_checkpoints.count,
                )
                dest_slabs, dest_slots = interior_checkpoints.dest
                cache.convolution_states[dest_slabs, dest_slots, linear_layer] = ckpt_conv
            else:
                raw, tail = packing.layout(convolution.shape[-1]).causal_conv(
                    self.in_proj_qkv(hidden), convolution, self.conv1d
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
        if interior_checkpoints is None:
            core, recurrent = scan(
                query, key, value, decay, beta, recurrent, packing.cu_seqlens, packing.max_row_len
            )
            return self._output(core, hidden), recurrent.float(), tail
        dest_slabs, dest_slots = interior_checkpoints.dest
        if single_pass:
            core, recurrent_final, ckpt_rec = gdn_varlen_chunk(
                query,
                key,
                value,
                decay,
                beta,
                recurrent,
                packing.cu_seqlens,
                packing.row_lengths,
                ckpt_entries=interior_checkpoints.row_offset_entries,
                pdl=use_pdl,
            )
            assert ckpt_rec is not None
            cache.recurrent_states[dest_slabs, dest_slots, linear_layer] = ckpt_rec
            return self._output(core, hidden), recurrent_final, tail
        if interior_checkpoints.contiguous_single:
            split = interior_checkpoints.single_offset
            core_1, recurrent_mid = scan(
                query[:, :split].contiguous(),
                key[:, :split].contiguous(),
                value[:, :split].contiguous(),
                decay[:, :split].contiguous(),
                beta[:, :split].contiguous(),
                recurrent,
                interior_checkpoints.seg1_cu_seqlens,
                interior_checkpoints.seg1_max_len,
            )
            recurrent_mid = recurrent_mid.float()
            cache.recurrent_states[dest_slabs, dest_slots, linear_layer] = recurrent_mid
            core_2, recurrent_tail = scan(
                query[:, split:].contiguous(),
                key[:, split:].contiguous(),
                value[:, split:].contiguous(),
                decay[:, split:].contiguous(),
                beta[:, split:].contiguous(),
                recurrent_mid,
                interior_checkpoints.seg2_cu_seqlens,
                interior_checkpoints.seg2_max_len,
            )
            core = torch.cat((core_1, core_2), dim=1)
            return self._output(core, hidden), recurrent_tail.float(), tail
        idx1, cu1 = interior_checkpoints.seg1_indices, interior_checkpoints.seg1_cu_seqlens
        core_1, recurrent_mid = scan(
            query[:, idx1].contiguous(),
            key[:, idx1].contiguous(),
            value[:, idx1].contiguous(),
            decay[:, idx1].contiguous(),
            beta[:, idx1].contiguous(),
            recurrent,
            cu1,
            interior_checkpoints.seg1_max_len,
        )
        recurrent_mid = recurrent_mid.float()
        init_2 = recurrent_mid.index_select(0, interior_checkpoints.row_indices)
        cache.recurrent_states[dest_slabs, dest_slots, linear_layer] = init_2
        idx2, cu2 = interior_checkpoints.seg2_indices, interior_checkpoints.seg2_cu_seqlens
        core_2, recurrent_tail = scan(
            query[:, idx2].contiguous(),
            key[:, idx2].contiguous(),
            value[:, idx2].contiguous(),
            decay[:, idx2].contiguous(),
            beta[:, idx2].contiguous(),
            init_2,
            cu2,
            interior_checkpoints.seg2_max_len,
        )
        core = torch.empty(
            (batch, tokens, config.linear_num_value_heads, config.linear_value_head_dim),
            dtype=core_1.dtype,
            device=core_1.device,
        )
        core[0, idx1] = core_1[0]
        core[0, idx2] = core_2[0]
        recurrent_final = recurrent_mid.clone()
        recurrent_final[interior_checkpoints.row_indices] = recurrent_tail.float()
        return self._output(core, hidden), recurrent_final, tail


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
    def __init__(self, config: Qwen4Config, cache_layer: int) -> None:
        super().__init__()
        self.config = config
        self.cache_layer = cache_layer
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
        self.qkvi_weight: Tensor | None = None
        self.pdl = decode_pdl()

    def fuse_projections(self) -> None:
        """Store ``[q_proj; k_proj; v_proj; indexer.index_qk_proj]`` as one tensor.

        The four ``Linear`` weights become row views of it (no extra memory), so
        attention runs one GEMM followed by one fused norm+RoPE+KV-store kernel.
        """
        parts = (self.q_proj, self.k_proj, self.v_proj, self.indexer.index_qk_proj)
        fused = torch.cat([part.weight.data for part in parts])
        start = 0
        for part in parts:
            part.weight.data = fused[start : start + part.out_features]
            start += part.out_features
        self.qkvi_weight = fused

    def forward(
        self,
        hidden: Tensor,
        positions: Tensor,
        cos: Tensor,
        sin: Tensor,
        cache,
        attention,
        *,
        kv_locations: tuple[Tensor, Tensor] | None = None,
    ) -> Tensor:
        config = self.config
        batch, tokens = hidden.shape[:2]
        heads, dim = config.num_attention_heads, config.head_dim
        if self.qkvi_weight is not None and hidden.is_cuda and hasattr(cache, "geometry"):
            geometry = cache.geometry
            base_pages, offsets = (
                kv_locations
                if kv_locations is not None
                else cache.page_locations(0, 0, geometry.block_units, positions)
            )
            projected = F.linear(hidden, self.qkvi_weight)
            query, gate, index_query = norms.qkvi_norm_rope_kv_store(
                projected,
                self.q_norm.weight,
                self.k_norm.weight,
                self.indexer.q_layernorm.weight,
                cos,
                sin,
                base_pages,
                offsets,
                cache.keys,
                cache.values,
                cache.index_rows,
                layer=self.cache_layer,
                full_layers=geometry.full_layers,
                rows_per_unit=geometry.unit_elements // geometry.index_dim,
                page_tokens=cache.page_tokens,
                q_heads=heads,
                kv_heads=config.num_key_value_heads,
                idx_heads=config.indexer_n_heads,
                head_dim=dim,
                idx_dim=config.indexer_head_dim,
                eps=config.rms_norm_eps,
                pdl=self.pdl,
            )
        else:
            query, gate = self.q_proj(hidden).view(batch, tokens, heads, 2 * dim).chunk(2, dim=-1)
            key = self.k_proj(hidden).view(batch, tokens, config.num_key_value_heads, dim)
            value = self.v_proj(hidden).view_as(key)
            rotary = (cos[:, :, None], sin[:, :, None])
            query = _norm_rope(self.q_norm, query, rotary)
            key = _norm_rope(self.k_norm, key, rotary)

            index_dim = config.indexer_head_dim
            projected = self.indexer.index_qk_proj(hidden)
            index_query = projected[..., : config.indexer_n_heads * index_dim].reshape(
                batch, tokens, config.indexer_n_heads, index_dim
            )
            index_query = _norm_rope(self.indexer.q_layernorm, index_query, rotary)
            index_key = projected[..., config.indexer_n_heads * index_dim :]

            pages, offsets = cache.page_locations(
                0, self.cache_layer, cache.geometry.block_units, positions
            )
            cache.keys[pages, offsets] = key
            cache.values[pages, offsets] = value
            cache.index_rows[cache.index_key_rows(self.cache_layer, positions)] = index_key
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

    def forward(self, x: Tensor) -> Tensor:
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
        shared =torch.sigmoid(self.shared_expert_gate(flat)) * self.shared_expert(flat)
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
    ) -> None:
        super().__init__()
        self.layer_type = config.layer_types[layer] if layer_type is None else layer_type
        if self.layer_type == "linear_attention":
            self.linear_attn = Qwen4GatedDeltaNet(config)
        else:
            if full_index is None:
                raise ValueError("full-attention layer needs its cache index")
            self.self_attn = Qwen4Attention(config, full_index)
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
            "qwen4 decode kernels: MoE %s (<= %d rows), PDL %s; prefill HC %s",
            decode_mode(), MAX_DECODE_ROWS, "on" if decode_pdl() else "off", self.hc_prefill,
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

    def fuse_hyper_projections(self) -> None:
        """Give every hyper-connection, GDN block, and attention block its one-GEMM projection (after loading)."""
        for module in self.modules():
            if isinstance(module, (Qwen4GatedResidual, Qwen4GatedDeltaNet, Qwen4Attention)):
                module.fuse_projections()

    def rotary(self, positions: Tensor, dtype: torch.dtype) -> tuple[Tensor, Tensor]:
        frequencies = positions.float().unsqueeze(-1) * self.inv_freq
        embedded = torch.cat((frequencies, frequencies), dim=-1)
        return embedded.cos().to(dtype), embedded.sin().to(dtype)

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
        interior_checkpoints: InteriorCheckpoints | None = None,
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
            hidden, multi = self._decode(token_ids, positions, cache, attention, recurrent_pool)
            return hidden, None, None, None, multi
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
                interior_checkpoints=interior_checkpoints,
            )
        ple_out = None
        recurrent_out, convolution_out = [], []
        kv_locations = (
            cache.page_locations(0, 0, cache.geometry.block_units, positions)
            if hasattr(cache, "geometry")
            else None
        )
        linear_index = 0
        for layer in self.layers:
            if layer.ple is not None:
                context, conv_state = ple_states
                added, context, conv_state = layer.ple(
                    hyper, token_ids, context, conv_state, packing,
                    interior_checkpoints=interior_checkpoints,
                    cache=cache,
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
                    interior_checkpoints=interior_checkpoints,
                    cache=cache,
                    linear_layer=linear_index,
                )
                recurrent_out.append(recurrent)
                convolution_out.append(convolution)
                linear_index += 1
            else:
                output = layer.self_attn(
                    mixed, positions, cos, sin, cache, attention, kv_locations=kv_locations
                )
            hyper = inject(hyper, output, weights)
            mixed, weights = layer.mlp_hyper_connection(hyper)
            hyper = inject(hyper, layer.mlp(mixed), weights)
        hidden, _ = self.hyper_connection_mixer(hyper)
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
        interior_checkpoints: InteriorCheckpoints | None = None,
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
        recurrent_out, convolution_out = [], []
        kv_locations = (
            cache.page_locations(0, 0, cache.geometry.block_units, positions)
            if hasattr(cache, "geometry")
            else None
        )
        linear_index = 0
        for index, layer in enumerate(self.layers):
            if mixed is None:
                if layer.ple is not None:
                    if pending is not None:
                        hyper = apply_pending(hyper, pending, config.hc_count)
                        pending = None
                    context, conv_state = ple_states
                    added, context, conv_state = layer.ple(
                        hyper[None], token_ids, context, conv_state, packing,
                        interior_checkpoints=interior_checkpoints,
                        cache=cache,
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
                    interior_checkpoints=interior_checkpoints,
                    cache=cache,
                    linear_layer=linear_index,
                )
                recurrent_out.append(recurrent)
                convolution_out.append(convolution)
                linear_index += 1
            else:
                output = layer.self_attn(
                    mixed[None], positions, cos, sin, cache, attention, kv_locations=kv_locations
                )
            assert logits is not None
            hyper, block, logits = region(index, hyper, output.reshape(tokens, -1).contiguous(), logits)
            if self.region_chains(index):
                mixed = block
            else:
                mixed, pending = None, (block, logits)
        multi, hidden, _ = self.hyper_connection_mixer.decode(hyper, pending)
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
        *,
        conv_pending: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, Tensor | None, tuple[Tensor, Tensor]]:
        """Speculative verification: T tokens per row ([B, T] ids and positions).

        ``_decode``'s kernels on B * T rows (fused hyper-connections, MoE, QSA with
        one query per verified token), the GDN recurrence through the pool's pending
        buffer, and no per-row state written besides the GDN state after token one:
        the caller commits the accepted prefix. Returns the final hidden [B, T, H],
        the multi stream [B, T, hc*H], the GDN convolution windows [B, L, C, 3 + T]
        (or None when fused GDN verification writes ``conv_pending`` directly),
        and the PLE (token history [B, 2 + T], convolution window [B, hc*H, 9 + T]).
        """
        from resin_models_cuda.qwen4.gdn_fused import fused_decode_enabled

        config = self.config
        rows, tokens = token_ids.shape
        flat = rows * tokens
        hyper = self.embed_tokens(token_ids.reshape(flat)).repeat(1, config.hc_count)
        cos, sin = self.rotary(positions, hyper.dtype)
        read = cache.state_slots((positions[:, 0] - 1).clamp_min(0))
        use_fused_gdn = conv_pending is not None and token_ids.is_cuda and fused_decode_enabled()
        convolution = None if use_fused_gdn else cache.convolution_states[read]
        pending: tuple[Tensor, Tensor] | None = None
        ple_state: tuple[Tensor, Tensor] | None = None
        windows = []
        kv_locations = (
            cache.page_locations(0, 0, cache.geometry.block_units, positions)
            if hasattr(cache, "geometry")
            else None
        )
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
                output, window = layer.linear_attn.verify(
                    mixed.view(rows, tokens, -1),
                    None if convolution is None else convolution[:, linear_index],
                    (recurrent_pool, linear_index),
                    conv_pending=conv_pending[linear_index] if use_fused_gdn else None,
                )
                if window is not None:
                    windows.append(window)
                linear_index += 1
            else:
                output = layer.self_attn(
                    mixed.view(rows, tokens, -1),
                    positions,
                    cos,
                    sin,
                    cache,
                    attention,
                    kv_locations=kv_locations,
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
            None if use_fused_gdn else torch.stack(windows, dim=1),
            ple_state,
        )

    def _decode(
        self, token_ids: Tensor, positions: Tensor, cache, attention, recurrent_pool
    ) -> tuple[Tensor, Tensor]:
        """One token per row; every state is read from and written to the arena.

        Same math as the prompt path, with each hyper-connection fused
        (``Qwen4GatedResidual.decode``): a block's gated residual add is carried as
        ``pending`` and applied by the next hyper-connection's norm kernel.
        Returns the final hidden state [rows, 1, hidden] and pre-mixer multi stream
        [rows, 1, hc*hidden].
        """
        config = self.config
        rows, tokens = token_ids.shape
        if tokens != 1:
            raise ValueError("Qwen4 decode takes one token per row")
        hyper = self.embed_tokens(token_ids[:, 0]).repeat(1, config.hc_count)
        cos, sin = self.rotary(positions, hyper.dtype)
        read = cache.state_slots((positions[:, 0] - 1).clamp_min(0))
        write = cache.state_slots(positions[:, 0])
        kv_locations = (
            cache.page_locations(0, 0, cache.geometry.block_units, positions)
            if hasattr(cache, "geometry")
            else None
        )
        pending: tuple[Tensor, Tensor] | None = None
        linear_index = 0
        for layer in self.layers:
            if layer.ple is not None:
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
                output = layer.self_attn(
                    mixed[:, None], positions, cos, sin, cache, attention, kv_locations=kv_locations
                )
            assert logits is not None
            pending = (output.reshape(rows, -1), logits)
            hyper, mixed, logits = layer.mlp_hyper_connection.decode(hyper, pending)
            assert logits is not None
            pending = (layer.mlp(mixed[:, None]).reshape(rows, -1), logits)
        multi, hidden, _ = self.hyper_connection_mixer.decode(hyper, pending)
        return hidden[:, None], multi[:, None]


class Qwen4MTP(nn.Module):
    """The checkpoint's multi-token predictor (``mtp.*``), as the speculative drafter.

    Reference: vLLM ``Qwen4ExpMultiTokenPredictor`` (residual_linear_shared fusion).
    ``fc_embedding(norm(embedding))`` is added to every stream of
    ``fc_hidden(norm(multi))`` (the norm over the whole hc*H width, ``fc_hidden``
    shared by the streams), then one QSA full-attention decoder layer with MoE and
    hyper-connections (no PLE), then the final mixer. Returns the mixed hidden
    [B, T, H] for the shared LM head and the pre-mixer multi stream [B, T, hc*H]
    that seeds the next draft step. Its KV lives in cache full layer ``cache_layer``.
    """

    def __init__(self, config: Qwen4Config, cache_layer: int) -> None:
        super().__init__()
        hidden, width, eps = config.hidden_size, config.hc_hidden_size, config.rms_norm_eps
        self.config = config
        self.fc_embedding = nn.Linear(hidden, hidden, bias=False)
        self.fc_hidden = nn.Linear(hidden, hidden, bias=False)
        self.pre_fc_norm_embedding = Qwen4RMSNorm(hidden, eps)
        self.pre_fc_norm_hidden = Qwen4RMSNorm(width, eps)
        self.layers = nn.ModuleList(
            [Qwen4DecoderLayer(config, 0, cache_layer, None, layer_type="full_attention")]
        )
        self.hyper_connection_mixer = Qwen4GatedResidual(config, use_combine=False)

    def fuse_hyper_projections(self) -> None:
        for module in self.modules():
            if isinstance(module, (Qwen4GatedResidual, Qwen4Attention)):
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
        # Checkpoint keys ``mtp.*`` land here; its KV is the cache's last full layer.
        self.mtp = Qwen4MTP(config, config.full_layer_count) if include_mtp else None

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
