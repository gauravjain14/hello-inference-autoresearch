"""Hopper (sm_90a) stand-ins for the Blackwell-only DeepSeek-V4.1 operators.

Stage-1 goal: correct and measurable, not fast. Each stand-in is assembled from existing sm90-capable pieces and
follows the checkpoint's reference math (inference/model.py and inference/kernel.py of DeepSeek-V4.1-Flash):

  K1 attention    FlashMLA sm100 fused Q-RoPE + sparse attention + inverse O-RoPE + FP8 cast
                  -> torch Q-RoPE, TileLang `unpack_kv` gather of the native 528 B FP8 / 288 B FP4 cache rows to BF16,
                     FlashMLA 15f13e5 sm90 `flash_mla_sparse_fwd` (attention sink, d_qk 512, h 64), torch inverse
                     O-RoPE. The output stays BF16 (no FP8 cast); O-A fake-quantizes it exactly like the reference.
  K2 indexer      DeepGEMM sm100 FP4 paged MQA logits (dense + CED sparse)
                  -> Triton FP4 paged MQA logits reading the native 68 B index rows (dense), CED consumers mask
                     non-candidate blocks to -inf over the dense logits (the reference's own formulation).
  K3 FP8 GEMM     DeepGEMM sm100 block-32 FP8xFP8 (and FP8 O-A einsum)
                  -> the checkpoint's TileLang block-32 `act_quant` + `fp8_gemm`; O-A uses BF16-dequantized `wo_a`
                     after fake-quantizing the input, which is exactly the reference formulation.
                     ARC_HOPPER_FP8_GEMM=sgl|native|native_invariant|native_sequential selects sgl-project
                     DeepGEMM's sm90 block-32 GEMM or the sm90/k3_fp8_gemm.py kernel instead (see
                     FP8_GEMM_BACKENDS and block32_projection).
  K4 MoE          FlashInfer TRT-LLM-gen MXFP8 x MXFP4 routed MoE (sm100)
                  -> FlashInfer 0.7.1 SM90 CUTLASS W4A16 MXFP4 fused MoE; the input is fake-quantized to MXFP8 first
                     (reference activation rounding), the SwiGLU intermediate stays BF16 inside the kernel.
Everything else in the runner (TileLang stores/metadata, TileKernels HC/Engram, DeepGEMM sm90 BF16/TF32 GEMMs,
DeepSelect) already has an sm90 path.
"""

from __future__ import annotations

import os
from functools import cache, partial

import torch
from torch import nn

ROPE_DIM = 64


@cache
def _capability(index: int) -> tuple[int, int]:
    return torch.cuda.get_device_capability(index)


def is_hopper(device: torch.device | int | None = None) -> bool:
    if not torch.cuda.is_available():
        return False
    if device is None:
        index = torch.cuda.current_device()
    elif isinstance(device, int):
        index = device
    else:
        device = torch.device(device)
        if device.type != "cuda":
            return False
        index = torch.cuda.current_device() if device.index is None else device.index
    return _capability(index)[0] == 9


# ----------------------------------------------------------------------------------------------------------------
# RoPE (non-NeoX: adjacent pairs are complex numbers), on the last ROPE_DIM features.


def rope_tail(x: torch.Tensor, positions: torch.Tensor, cos_sin: torch.Tensor, *, inverse=False,
              checkpoint_rounding=False) -> torch.Tensor:
    """Rotate x[..., -64:] in place. x: [rows, heads, dim] (or [rows, dim]); positions: [rows]; cos_sin: [P, 64] fp32
    holding (cos | sin) halves, as built by attention._cos_sin. Matches apply_rotary_emb (complex multiply in fp32,
    rounded back to x.dtype).

    checkpoint_rounding: round exactly as the checkpoint's apply_rotary_emb does on CUDA (a complex64 multiply, which
    computes re = fmaf(x0, cos, -(x1 * sin)) and im = fmaf(x0, sin, x1 * cos)) and as the Blackwell fused transform
    does. The default form rounds both products and then the sum; it differs in ~2e-5 of the BF16 results, which is
    enough to flip FP4 codes of the indexer query and therefore index top-k members. A BF16 x times an fp32 cos/sin
    is exact in fp64, so one fp64 multiply-add rounded once to fp32 is the fused result."""
    half = ROPE_DIM // 2
    table = cos_sin.index_select(0, positions.flatten().long())
    cos, sin = table[:, :half], table[:, half:]
    if inverse:
        sin = -sin
    tail = x[..., -ROPE_DIM:]
    pairs = tail.float().unflatten(-1, (half, 2))
    if x.ndim == 3:
        cos, sin = cos[:, None], sin[:, None]
    real, imag = pairs[..., 0], pairs[..., 1]
    if checkpoint_rounding:
        r64 = real.double()
        rotated = torch.stack(((r64 * cos.double() + (-(imag * sin)).double()).float(),
                               (r64 * sin.double() + (imag * cos).double()).float()), -1).flatten(-2)
    else:
        rotated = torch.stack((real * cos - imag * sin, real * sin + imag * cos), -1).flatten(-2)
    tail.copy_(rotated)
    return x


# ----------------------------------------------------------------------------------------------------------------
# Discrete-choice probe (fidelity gate): how stable are the indexer top-k sets and the MoE top-k expert ids?
# Enabled only with ARC_DISCRETE_PROBE=1 and never inside CUDA-graph capture (it synchronizes).

PROBE_STATS: dict[str, dict[str, float]] = {}


def probe_enabled() -> bool:
    return os.environ.get("ARC_DISCRETE_PROBE") == "1" and not torch.cuda.is_current_stream_capturing()


def _probe_add(name: str, **values) -> None:
    rec = PROBE_STATS.setdefault(name, {})
    for key, value in values.items():
        rec[key] = rec.get(key, 0.0) + float(value)


def probe_selection(name: str, low: torch.Tensor, ref: torch.Tensor, k: int, end: torch.Tensor) -> None:
    """Compare the top-k set chosen from `low` (the engine's precision) with the one from `ref` (reference precision)
    on rows whose valid length exceeds k, and count ties at the k-th boundary in `low`."""
    rows = end > k
    if not bool(rows.any()):
        return
    columns = torch.arange(low.shape[-1], device=low.device)
    mask = columns[None, :] >= end[:, None].long()
    a = low.float().masked_fill(mask, float("-inf"))[rows]
    b = ref.float().masked_fill(mask, float("-inf"))[rows]
    top_a = a.topk(k + 1, dim=-1)
    top_b = b.topk(k, dim=-1).indices
    sel_a = torch.zeros_like(a, dtype=torch.bool).scatter_(1, top_a.indices[:, :k], True)
    sel_b = torch.zeros_like(b, dtype=torch.bool).scatter_(1, top_b, True)
    differ = (sel_a & ~sel_b).sum(-1)
    _probe_add(name, rows=int(rows.sum()), rows_identical=int((differ == 0).sum()), swapped=int(differ.sum()),
               boundary_ties=int((top_a.values[:, k - 1] == top_a.values[:, k]).sum()), k=k * int(rows.sum()))


# ----------------------------------------------------------------------------------------------------------------
# K1: sparse MLA attention.


def _attn_backend() -> str:
    """ARC_HOPPER_ATTN selects the sm90 attention path: "native" (default: the sparse MLA kernel in
    sm90/k1_sparse_mla.py on the native cache rows, decode and prefill), "flashmla" (the stage-1 stand-in: BF16
    gathers + FlashMLA 15f13e5), or "tilelang" (stand-in gathers + the torch reference attention)."""
    return os.environ.get("ARC_HOPPER_ATTN", "native")


@cache
def _flash_mla_sm90():
    if _attn_backend() == "tilelang":
        return None
    try:
        import flash_mla_sm90

        return flash_mla_sm90
    except Exception:  # noqa: BLE001  (the image build marks a failed FlashMLA sm90 build)
        return None


def sparse_attention_reference(q, kv, attn_sink, indices, scale):
    """Checkpoint reference semantics (inference/kernel.py sparse_attn), in fp32 torch.
    q: [rows, h, d] bf16, kv: [n, d] bf16, indices: [rows, topk] int (-1 invalid). Returns bf16 [rows, h, d]."""
    rows, heads, dim = q.shape
    valid = indices >= 0
    gathered = kv[indices.clamp_min(0).long()].float()  # [rows, topk, d]
    scores = torch.einsum("rhd,rtd->rht", q.float(), gathered) * scale
    scores = scores.masked_fill(~valid[:, None, :], float("-inf"))
    peak = torch.maximum(scores.amax(-1), torch.full_like(scores[..., 0], -1e30))
    weights = torch.exp(scores - peak[..., None])
    total = weights.sum(-1) + torch.exp(attn_sink.float()[None] - peak)
    out = torch.einsum("rht,rtd->rhd", weights, gathered) / total[..., None]
    return out.to(q.dtype)


def _sparse_attention(q, kv, attn_sink, indices, scale):
    """q [rows, 64, 512] bf16; kv [n, 512] bf16; indices [rows, topk] int32 into kv (-1 invalid)."""
    module = _flash_mla_sm90()
    if module is None:
        return sparse_attention_reference(q, kv, attn_sink, indices, scale)
    pad = -indices.shape[-1] % 128  # sm90 prefill kernel: topk % (2 * B_TOPK) == 0
    if pad:
        indices = torch.nn.functional.pad(indices, (0, pad), value=-1)
    if kv.shape[0] == 0:
        kv = kv.new_zeros(1, kv.shape[-1])
    out, _, _ = module.flash_mla_sparse_fwd(
        q.contiguous(), kv[:, None].contiguous(), indices[:, None].int().contiguous(), scale, 512,
        attn_sink.float().contiguous())
    return out


@cache
def _k1_kernel():
    """The native-row sparse MLA kernel (sm90/k1_sparse_mla.py) unless ARC_HOPPER_ATTN selects the stand-in. An import
    failure falls back to the stand-in with a warning (Triton compiles at first launch, so compile errors surface
    there, not here)."""
    if _attn_backend() != "native":
        return None
    try:
        from resin_models_cuda.deepseek_v41.sm90.k1_sparse_mla import kernel_fn

        return kernel_fn
    except Exception as error:  # noqa: BLE001
        import warnings

        warnings.warn(f"K1 native attention unavailable ({type(error).__name__}: {error}); using the FlashMLA "
                      "stand-in. Set ARC_HOPPER_ATTN=flashmla to select it explicitly.", RuntimeWarning, stacklevel=2)
        return None


# Set by the runner from its rank agreement (cuda.rank_invariant_settings); None until then.
_vllm_prefill_agreed: bool | None = None


def vllm_prefill_selected() -> bool:
    """ARC_HOPPER_ATTN_PREFILL: unset or "vllm" selects vLLM's prefill attention (the default since gate batch 3),
    "native" selects K1's native-row prefill."""
    return os.environ.get("ARC_HOPPER_ATTN_PREFILL", "vllm") == "vllm"


@cache
def _vllm_prefill():
    """sm90/vllm_sparse_prefill.prefill_attention unless ARC_HOPPER_ATTN_PREFILL=native (vLLM's prefill is the default,
    gate batch 3), else None. Imports the module and flash_mla_sm90 on the first call
    (attention._prepare_attention_hopper makes it at load); a failure keeps K1's native-row prefill with a warning."""
    if not vllm_prefill_selected():
        return None
    try:
        from resin_models_cuda.deepseek_v41.sm90 import vllm_sparse_prefill

        vllm_sparse_prefill._flash_mla_sm90()
        return vllm_sparse_prefill.prefill_attention
    except Exception as error:  # noqa: BLE001
        import warnings

        warnings.warn(f"vLLM prefill attention unavailable ({type(error).__name__}: {error}); falling back to "
                      "K1 native-row prefill.", RuntimeWarning, stacklevel=2)
        return None


def vllm_prefill_local() -> tuple[bool, bool]:
    """This rank's (selected, importable) for the vLLM prefill path: the inputs of the runner's rank agreement."""
    return vllm_prefill_selected(), _vllm_prefill() is not None


def set_vllm_prefill_agreed(enabled: bool | None) -> None:
    """Record the runner's rank agreement so every rank takes the same prefill path; None returns to this
    process's own import result (single-process use)."""
    global _vllm_prefill_agreed
    _vllm_prefill_agreed = enabled


def vllm_prefill_attention(device=None):
    """vLLM v0.33.0's prefill attention path on Hopper (the default; ARC_HOPPER_ATTN_PREFILL=native disables it), or
    None. After a runner's rank agreement, None on every rank unless every rank can run it."""
    if not is_hopper(device) or _vllm_prefill_agreed is False:
        return None
    return _vllm_prefill()


def native_attention_available(device=None) -> bool:
    """True on Hopper when the K1 kernel is importable (prefill then reads native rows too)."""
    return is_hopper(device) and _k1_kernel() is not None


def native_sparse_attention(attention, query, positions, cache, indices, *, extra_cache=None, extra_indices=None):
    """K1 on the native cache rows: window rows (FP8) + extra rows (FP4 compressed or FP8 draft) addressed as
    page * tokens_per_page + slot, -1 = none. Q-RoPE, attention with sink and inverse RoPE in the kernel."""
    heads, dim = attention.n_local_heads, attention.head_dim
    q = query.reshape(-1, heads, dim)
    rows = q.shape[0]
    window = indices.reshape(rows, -1).int()
    if extra_cache is not None and extra_indices is not None:
        extra = extra_indices.reshape(rows, -1).int()
    else:
        extra_cache, extra = cache, window[:, :0]
    out = _k1_kernel()(q, positions.flatten().int(), attention.cos_sin, cache, window, extra_cache, extra,
                       attention.attn_sink, attention.softmax_scale)
    groups = attention.n_local_groups
    return (out.view(rows, groups, heads // groups * dim),)


try:  # Triton is a hard dependency of the CUDA package on Linux.
    import triton
    import triton.language as tl

    @triton.jit
    def _native_rows_kernel(
        table, indices, rows, overflow, size, count, BLOCK: tl.constexpr
    ):
        """rows = table[indices] as int32 (-1 = none). Any other index outside the table is clamped (below -1 to
        none, past the end to the last row) and sets the overflow byte, which this kernel never clears."""
        offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        inside = offsets < count
        index = tl.load(indices + offsets, mask=inside, other=-1).to(tl.int64)
        valid = inside & (index >= 0) & (size > 0)
        row = tl.load(table + tl.minimum(index, size - 1), mask=valid, other=-1)
        tl.store(rows + offsets, row.to(tl.int32), mask=inside)
        outside = inside & ((index < -1) | (index >= size))
        if tl.max(outside.to(tl.int32), axis=0) > 0:
            tl.store(overflow, 1)

except Exception:  # noqa: BLE001  (no Triton: native_rows runs the torch path)
    _native_rows_kernel = None


def native_rows(table, indices, overflow):
    """attention._native_rows on the GPU in one launch: K1 prefill indices into ``table`` (-1 = none) as int32
    cache rows, an out-of-range index clamped and OR-ed into the 0-d bool device flag ``overflow``. Without Triton,
    the torch path (attention._native_rows_torch) instead."""
    if _native_rows_kernel is None:
        from resin_models_cuda.deepseek_v41.attention import _native_rows_torch

        return _native_rows_torch(table, indices, overflow)
    size = table.numel()
    flat = indices.reshape(-1).contiguous()
    rows = torch.empty(flat.shape, dtype=torch.int32, device=flat.device)
    if flat.numel():
        block = 1024
        _native_rows_kernel[(triton.cdiv(flat.numel(), block),)](
            # An empty table still needs a valid pointer; size 0 masks every load.
            table.reshape(-1).contiguous() if size else flat,
            flat,
            rows,
            overflow.view(torch.uint8),
            size,
            flat.numel(),
            BLOCK=block,
        )
    return rows.view(indices.shape)


def hopper_fused_attention(attention, query, positions, cache_or_values, indices, *, extra_cache=None,
                           extra_indices=None, prefill=False):
    """Replacement for attention.fused_attention on sm90. Returns a 1-tuple (BF16 [rows, groups, width])."""
    from resin_models_cuda.deepseek_v41.kernels import unpack_kv

    from resin_models_cuda.deepseek_v41.lane_m import flag

    if not prefill and _k1_kernel() is not None:  # lane K's K1 (ARC_HOPPER_ATTN=flashmla restores the stand-in)
        return native_sparse_attention(attention, query, positions, cache_or_values, indices,
                                       extra_cache=extra_cache, extra_indices=extra_indices)

    heads, dim = attention.n_local_heads, attention.head_dim
    flat_positions = positions.flatten()
    if flag("fused_attn_glue") and not prefill:
        return _hopper_decode_attention_fused(attention, query, flat_positions, cache_or_values, indices,
                                              extra_cache, extra_indices)
    q = query.reshape(-1, heads, dim).clone()
    rows = q.shape[0]
    rope_tail(q, flat_positions, attention.cos_sin)
    if prefill:
        kv = cache_or_values.reshape(-1, dim)
        index = indices.reshape(rows, -1).int()
    else:
        window = indices.reshape(rows, -1).int()
        width = window.shape[1]
        kv_window = unpack_kv(cache_or_values, window.flatten().contiguous())
        base = torch.arange(rows, device=q.device, dtype=torch.int32)[:, None] * width
        index = torch.where(window >= 0, base + torch.arange(width, device=q.device, dtype=torch.int32), -1)
        kv = kv_window
        if extra_cache is not None and extra_indices is not None:
            extra = extra_indices.reshape(rows, -1).int()
            extra_width = extra.shape[1]
            kv_extra = unpack_kv(extra_cache, extra.flatten().contiguous())
            offset = rows * width
            base = offset + torch.arange(rows, device=q.device, dtype=torch.int32)[:, None] * extra_width
            index = torch.cat((index, torch.where(
                extra >= 0, base + torch.arange(extra_width, device=q.device, dtype=torch.int32), -1)), -1)
            kv = torch.cat((kv_window, kv_extra))
    out = _sparse_attention(q, kv, attention.attn_sink, index, attention.softmax_scale)
    rope_tail(out, flat_positions, attention.cos_sin, inverse=True)
    groups = attention.n_local_groups
    return (out.reshape(rows, groups, heads // groups * dim),)


def _hopper_decode_attention_fused(attention, query, flat_positions, cache, indices, extra_cache, extra_indices):
    """Lane M: decode/verify/draft glue around the same stand-in kernels (unpack_kv gathers + FlashMLA sm90):
    one launch for Q copy + RoPE, one for all index math, gathers written straight into one KV buffer (no cat),
    one in-place inverse RoPE."""
    from resin_models_cuda.deepseek_v41.kernels import unpack_kv_kernel
    from resin_models_cuda.deepseek_v41.lane_m import rope_inverse_, rope_query, sparse_index

    heads, dim = attention.n_local_heads, attention.head_dim
    q = rope_query(query, flat_positions, attention.cos_sin, heads, dim)
    rows = q.shape[0]
    window = indices.reshape(rows, -1)
    extra = None if extra_cache is None or extra_indices is None else extra_indices.reshape(rows, -1)
    index = sparse_index(window, extra)
    width = window.shape[1]
    total = rows * (width + (0 if extra is None else extra.shape[1]))
    kv = torch.empty((max(total, 1), dim), dtype=torch.bfloat16, device=q.device)
    _unpack_into(cache, window, kv[: rows * width])
    if extra is not None:
        _unpack_into(extra_cache, extra, kv[rows * width : total])
    module = _flash_mla_sm90()
    if module is None:
        out = sparse_attention_reference(q, kv, attention.attn_sink, index, attention.softmax_scale)
    else:
        out, _, _ = module.flash_mla_sparse_fwd(q, kv[:, None], index[:, None], attention.softmax_scale, 512,
                                                attention.attn_sink.float().contiguous())
    rope_inverse_(out, flat_positions, attention.cos_sin)
    groups = attention.n_local_groups
    return (out.reshape(rows, groups, heads // groups * dim),)


def _unpack_into(cache, indices, out):
    """kernels.unpack_kv with a caller-provided output (a slice of the shared KV buffer)."""
    from resin_models_cuda.deepseek_v41.kernels import unpack_kv_kernel

    flat = indices.reshape(-1)
    flat = flat if flat.dtype == torch.int32 and flat.is_contiguous() else flat.int().contiguous()
    if not flat.numel():
        return out
    pages, tokens, _, row_bytes = cache.shape
    unpack_kv_kernel(tokens, row_bytes, cache.stride(0))(cache, flat, out)
    return out


# ----------------------------------------------------------------------------------------------------------------
# K3: projections.


def dequantize_block32(weight: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """FP8 [N, K] with UE8M0 [ceil(N/32), K/32] block scales -> BF16, as the checkpoint's convert.py does for wo_a."""
    n, k = weight.shape
    blocks = scale.float().repeat_interleave(32, 0)[:n].repeat_interleave(32, 1)[:, :k]
    return (weight.float() * blocks).bfloat16()


def fp8_block32_linear(value: torch.Tensor, weight: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Reference block-32 FP8 projection: per-token block-32 UE8M0 activation cast, block-scaled FP8 GEMM (TileLang,
    the checkpoint's own kernels). value [..., K] bf16 -> [..., N] bf16. A cast its producer already wrote
    (lane_m.attach_block32, RESIN_KF_HC_QUANT) replaces act_quant; its bytes are act_quant's."""
    from resin_models_cuda.deepseek_v41.kernels import act_quant, fp8_gemm
    from resin_models_cuda.deepseek_v41.lane_m import attached_block32

    flat = value.reshape(-1, value.shape[-1])
    if not flat.shape[0]:
        return value.new_empty(*value.shape[:-1], weight.shape[0], dtype=torch.bfloat16)
    attached = attached_block32(value) if value.dtype == torch.bfloat16 else None
    if attached is not None:
        quantized, scales = attached[0].view(torch.float8_e4m3fn), attached[1].view(torch.float8_e8m0fnu)
    else:
        quantized, scales = act_quant(flat.bfloat16(), 32, "ue8m0", torch.float8_e8m0fnu)
    output = fp8_gemm(quantized, scales, weight, scale, torch.float8_e8m0fnu, block_size=32)
    return output.view(*value.shape[:-1], weight.shape[0])


class HopperOutputProjection(nn.Module):
    """Grouped O-A on sm90: the reference's BF16 `wo_a` einsum after block-32 FP8 fake quantization of the input."""

    weight: torch.Tensor

    def __init__(self, source, groups: int, rank: int):
        super().__init__()
        width = source.weight.shape[-1]
        weight = dequantize_block32(source.weight.detach(), source.scale.detach())
        self.register_buffer("weight", weight.reshape(groups, rank, width).contiguous())

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        from resin_models_cuda.deepseek_v41.kernels import act_quant

        rows = values.shape[0]
        groups, rank, width = self.weight.shape
        values = values.reshape(rows, groups, width).contiguous()
        if rows:
            act_quant(values.view(-1, width), 32, "ue8m0", torch.float8_e8m0fnu, inplace=True)
        return torch.bmm(values.transpose(0, 1), self.weight.transpose(1, 2)).transpose(0, 1)


class NativeOutputProjection(nn.Module):
    """Grouped O-A on sm90 with the FP8 `wo_a` kept in the checkpoint layout (sm90/k3_fp8_gemm.py): one launch over
    the groups with the activation cast fused for decode-sized calls, BF16 copies and DeepGEMM's bf16_gemm_nt
    (cuBLASLt) per group for prefill-sized ones. Same math as HopperOutputProjection, half the resident weight bytes,
    and the attention output is not modified. `invariant` selects the kernel's row-count invariant order
    (k3_fp8_gemm.INVARIANT_ORDERS; one config at every row count, no cuBLASLt)."""

    weight: torch.Tensor
    scale: torch.Tensor

    def __init__(self, source, groups: int, rank: int, invariant: str | None = None):
        super().__init__()
        from resin_models_cuda.deepseek_v41.sm90.k3_fp8_gemm import Fp8Block32Gemm

        width = source.weight.shape[-1]
        if rank % 32:
            raise ValueError("grouped O-A needs 32-row aligned groups")
        weight = source.weight.detach().reshape(groups, rank, width).contiguous()
        scale = source.scale.detach().reshape(groups, rank // 32, width // 32).contiguous()
        self.register_buffer("weight", weight)
        self.register_buffer("scale", scale)
        self.gemm = Fp8Block32Gemm(weight, scale, invariant=invariant)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        groups, _, width = self.weight.shape
        return self.gemm(values.reshape(values.shape[0], groups, width))


# Block-32 FP8 GEMM backends (ARC_HOPPER_FP8_GEMM):
#   tilelang  the checkpoint's TileLang act_quant + fp8_gemm; O-A as HopperOutputProjection (default)
#   sgl       sgl-project DeepGEMM's sm90 block-32 GEMM (sm90/sgl_block32_gemm.py) after a block-32 activation cast;
#             O-A as HopperOutputProjection
#   native    the Triton kernel in sm90/k3_fp8_gemm.py: activation cast fused for decode-sized calls, BF16 copies and
#             DeepGEMM's bf16_gemm_nt (cuBLASLt) for prefill-sized ones; O-A as NativeOutputProjection
#   native_invariant   the same kernel with one config per projection at every row count (k3_fp8_gemm.invariant_plan,
#             order "split"): FP8 MMA with per-32 promotion, a fixed K split count, no cuBLASLt, so a row's output
#             does not depend on the other rows of the batch; O-A as NativeOutputProjection in the same order
#   native_sequential  as native_invariant without K splits (order "sequential"): each output sums K in order, the
#             per-element order of TileLang's fp8_gemm
FP8_GEMM_BACKENDS = ("tilelang", "sgl", "native", "native_invariant", "native_sequential")
# The native backends and their k3_fp8_gemm.Fp8Block32Gemm invariant order (None: planned per row count).
_NATIVE_FP8_GEMM_ORDERS = {"native": None, "native_invariant": "split", "native_sequential": "sequential"}

# Set by the runner from its rank agreement (cuda.rank_invariant_settings); None until then.
_fp8_gemm_agreed: str | None = None


def fp8_gemm_selected() -> str:
    """This process's ARC_HOPPER_FP8_GEMM (unset: tilelang). An unknown value raises."""
    value = os.environ.get("ARC_HOPPER_FP8_GEMM", "") or "tilelang"
    if value not in FP8_GEMM_BACKENDS:
        raise ValueError(f"ARC_HOPPER_FP8_GEMM must be one of {', '.join(FP8_GEMM_BACKENDS)}, got {value!r}")
    return value


@cache
def fp8_gemm_available(backend: str) -> bool:
    """Whether this process can run `backend`: one small projection is built and run on the current CUDA device at a
    decode-sized and a prefill-sized row count (for sgl this loads the fork and JIT-compiles a kernel with nvcc; for
    native it compiles the Triton kernels and runs DeepGEMM's bf16_gemm_nt) and its output checked. Called before the
    runner's rank agreement, so a rank without a working toolchain fails the agreement instead of the first forward or
    graph capture."""
    try:
        device = torch.device("cuda", torch.cuda.current_device())
        weight = torch.full((64, 128), 0.5, device=device).to(torch.float8_e4m3fn)
        scale = torch.full((2, 4), 128, dtype=torch.uint8, device=device).view(torch.float8_e8m0fnu)  # 2^1
        projection = block32_projection(weight, scale, backend=backend)
        for rows in (2, 96):
            output = projection(torch.ones(rows, 128, dtype=torch.bfloat16, device=device))
            torch.cuda.synchronize(device)
            if not torch.equal(output.float(), torch.full((rows, 64), 128.0, device=device)):
                raise RuntimeError(f"probe projection returned wrong values at {rows} rows")
        return True
    except Exception as error:  # noqa: BLE001
        import warnings

        warnings.warn(f"block-32 FP8 GEMM backend {backend!r} is unavailable: {type(error).__name__}: {error}",
                      RuntimeWarning, stacklevel=2)
        return False


def fp8_gemm_refusal(backend: str) -> str | None:
    """Why no process may run `backend` here (every rank refuses through the agreement), or None. sgl is refused
    when its DeepGEMM build would share the engine's DeepGEMM runtime (sgl_block32_gemm.shared_state_with_upstream)."""
    if backend == "sgl":
        from resin_models_cuda.deepseek_v41.sm90 import sgl_block32_gemm

        return sgl_block32_gemm.shared_state_with_upstream()
    return None


def fp8_gemm_local() -> tuple[str | None, int]:
    """This rank's (selected backend, status) for the runner's rank agreement (cuda.rank_invariant_settings): status
    1 = it can run the backend, 0 = it cannot (every rank then falls back to tilelang), -1 = refused
    (fp8_gemm_refusal; every rank then raises). An invalid ARC_HOPPER_FP8_GEMM gives (None, 0) instead of raising
    here, so the agreement still runs on every rank and then raises on every rank."""
    try:
        selected = fp8_gemm_selected()
    except ValueError:
        return None, 0
    if selected == "tilelang":
        return selected, 1
    reason = fp8_gemm_refusal(selected)
    if reason:
        import warnings

        warnings.warn(f"ARC_HOPPER_FP8_GEMM={selected} refused: {reason}", RuntimeWarning, stacklevel=2)
        return selected, -1
    return selected, int(fp8_gemm_available(selected))


def set_fp8_gemm_agreed(backend: str | None) -> None:
    """Record the runner's rank agreement; None returns to this process's own selection (single-process use)."""
    global _fp8_gemm_agreed
    if backend is not None and backend not in FP8_GEMM_BACKENDS:
        raise ValueError(backend)
    _fp8_gemm_agreed = backend


def fp8_gemm_backend() -> str:
    """The block-32 FP8 GEMM backend projections are prepared with: the runner's agreement, else this process's
    selection when it can run it, else tilelang."""
    if _fp8_gemm_agreed is not None:
        return _fp8_gemm_agreed
    selected = fp8_gemm_selected()
    if selected == "tilelang":
        return selected
    reason = fp8_gemm_refusal(selected)
    if reason:
        raise RuntimeError(f"ARC_HOPPER_FP8_GEMM={selected} refused: {reason}")
    return selected if fp8_gemm_available(selected) else "tilelang"


def block32_projection(weight: torch.Tensor, scale: torch.Tensor, *, backend: str | None = None):
    """A callable value [..., K] BF16 -> [..., N] BF16 for one prepared block-32 FP8 projection (e4m3 [N, K] and
    UE8M0 [ceil(N/32), K/32] scales, checkpoint layout), on the agreed backend (or `backend`). A shape the sgl GEMM
    does not take runs on tilelang."""
    backend = backend or fp8_gemm_backend()
    if backend in _NATIVE_FP8_GEMM_ORDERS:
        from resin_models_cuda.deepseek_v41.sm90.k3_fp8_gemm import Fp8Block32Gemm

        return Fp8Block32Gemm(weight, scale, invariant=_NATIVE_FP8_GEMM_ORDERS[backend])
    if backend == "sgl":
        from resin_models_cuda.deepseek_v41.sm90.sgl_block32_gemm import SglBlock32Gemm

        if SglBlock32Gemm.supports(*weight.shape):
            return SglBlock32Gemm(weight, scale)
    return partial(fp8_block32_linear, weight=weight, scale=scale)


def output_projection(source, groups: int, rank: int) -> nn.Module:
    """The grouped O-A module for the agreed backend."""
    backend = fp8_gemm_backend()
    if backend in _NATIVE_FP8_GEMM_ORDERS:
        return NativeOutputProjection(source, groups, rank, invariant=_NATIVE_FP8_GEMM_ORDERS[backend])
    return HopperOutputProjection(source, groups, rank)


# ----------------------------------------------------------------------------------------------------------------
# K2: indexer.

try:  # Triton is a hard dependency of the CUDA package on Linux.
    import triton
    import triton.language as tl

    @triton.jit
    def _fp4_paged_mqa_logits_kernel(
        q_ptr, w_ptr, cache_ptr, table_ptr, len_ptr, out_ptr,
        table_stride, out_stride, page_stride, cache_offset, width,
        TOKENS: tl.constexpr, HEADS: tl.constexpr, BLOCK_T: tl.constexpr,
    ):
        """logits[r, t] = sum_h w[r, h] * relu(q[r, h] . k[t]) over the native FP4 index cache.
        Index pages hold TOKENS x 64 B of packed e2m1 (low nibble = even element) then TOKENS x 4 UE8M0 bytes."""
        row = tl.program_id(0)
        tile = tl.program_id(1)
        t = tile * BLOCK_T + tl.arange(0, BLOCK_T)
        length = tl.load(len_ptr + row)
        in_range = t < width
        if tile * BLOCK_T >= length:  # whole tile beyond this row's causal length
            tl.store(out_ptr + row * out_stride + t, tl.full((BLOCK_T,), float("-inf"), tl.float32).to(
                out_ptr.dtype.element_ty), mask=in_range)
        else:
            valid = t < length
            page = tl.load(table_ptr + row * table_stride + t // TOKENS, mask=valid, other=-1)
            valid = valid & (page >= 0)
            base = page.to(tl.int64) * page_stride + cache_offset
            slot = (t % TOKENS).to(tl.int64)
            cols = tl.arange(0, 64)
            values = tl.load(cache_ptr + base[:, None] + slot[:, None] * 64 + cols[None, :], mask=valid[:, None],
                             other=0)
            exps = tl.load(cache_ptr + base[:, None] + TOKENS * 64 + slot[:, None] * 4 + (cols // 16)[None, :],
                           mask=valid[:, None], other=127).to(tl.uint32)
            scale = (exps << 23).to(tl.float32, bitcast=True)
            lo = values & 15
            hi = (values >> 4) & 15
            # e2m1 magnitude codes 0..7 -> 0, .5, 1, 1.5, 2, 3, 4, 6
            lo_m = (lo & 7).to(tl.float32)
            hi_m = (hi & 7).to(tl.float32)
            lo_v = tl.where(lo_m < 4, lo_m * 0.5, tl.where(lo_m < 6, lo_m - 2, (lo_m - 4) * 2))
            hi_v = tl.where(hi_m < 4, hi_m * 0.5, tl.where(hi_m < 6, hi_m - 2, (hi_m - 4) * 2))
            lo_v = tl.where(lo >= 8, -lo_v, lo_v) * scale
            hi_v = tl.where(hi >= 8, -hi_v, hi_v) * scale
            heads = tl.arange(0, HEADS)
            q_even = tl.load(q_ptr + row * HEADS * 128 + heads[:, None] * 128 + cols[None, :] * 2)
            q_odd = tl.load(q_ptr + row * HEADS * 128 + heads[:, None] * 128 + cols[None, :] * 2 + 1)
            scores = tl.dot(q_even, tl.trans(lo_v.to(tl.bfloat16)))
            scores += tl.dot(q_odd, tl.trans(hi_v.to(tl.bfloat16)))
            weights = tl.load(w_ptr + row * HEADS + heads).to(tl.float32)
            logits = tl.sum(tl.maximum(scores, 0.0) * weights[:, None], axis=0)
            logits = tl.where(valid, logits, float("-inf"))
            tl.store(out_ptr + row * out_stride + t, logits.to(out_ptr.dtype.element_ty), mask=in_range)

except Exception:  # noqa: BLE001  (no Triton: fp4_paged_mqa_logits runs the torch reference)
    _fp4_paged_mqa_logits_kernel = None


def fp4_paged_mqa_logits(q, weights, index_cache, block_table, lengths, width, *, out_dtype=torch.bfloat16):
    """q: [rows, heads, 128] bf16 (FP4-rounded values); weights: [rows, heads]; index_cache: the runner's
    [pages, tokens, 1, 68] uint8 view; block_table: [rows, pages] int32; lengths: [rows] int32. -> [rows, width].
    Without Triton, fp4_paged_mqa_logits_reference (one host sync per row) fills the same output."""
    rows, heads, dim = q.shape
    assert dim == 128 and index_cache.shape[-1] == 68 and index_cache.dtype == torch.uint8
    tokens = index_cache.shape[1]
    # Row stride padded to 1024 bytes, as DeepSelect expects for its top-k inputs.
    stride = (width * out_dtype.itemsize + 1023) // 1024 * 1024 // out_dtype.itemsize
    out = torch.empty(rows, stride, dtype=out_dtype, device=q.device)[:, :width]
    if not rows or not width:
        return out
    if _fp4_paged_mqa_logits_kernel is None:
        return out.copy_(
            fp4_paged_mqa_logits_reference(
                q, weights, index_cache, block_table, lengths, width
            )
        )
    storage = index_cache.untyped_storage()
    base = torch.empty(0, dtype=torch.uint8, device=q.device).set_(storage)
    block = 64
    grid = (rows, triton.cdiv(width, block))
    _fp4_paged_mqa_logits_kernel[grid](
        q.contiguous(), weights.float().contiguous(), base, block_table.int().contiguous(),
        lengths.int().contiguous(), out, block_table.shape[1], out.stride(0), index_cache.stride(0),
        index_cache.storage_offset(), width, TOKENS=tokens, HEADS=heads, BLOCK_T=block, num_warps=4)
    return out


def fp4_paged_mqa_logits_reference(q, weights, index_cache, block_table, lengths, width):
    """Torch reference of the same equation (dequantize every visible key, fp32 math)."""
    from resin_models_cuda.deepseek_v41.upstream.cache_common import FP4_INDEX_KV_FORMAT, split_kv_cache

    _, (data, sf, _) = split_kv_cache(index_cache, FP4_INDEX_KV_FORMAT)
    tokens = index_cache.shape[1]
    table = {0: [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]}[0]
    lut = torch.tensor(table + [-v for v in table], device=q.device)
    out = torch.full((q.shape[0], width), float("-inf"), device=q.device)
    for row in range(q.shape[0]):
        n = int(lengths[row])
        if not n:
            continue
        t = torch.arange(n, device=q.device)
        pages = block_table[row, t // tokens].long()
        raw = data.view(torch.uint8)[pages, t % tokens].long()  # [n, 64]
        values = torch.stack((lut[raw & 15], lut[(raw >> 4) & 15]), -1).flatten(1)  # [n, 128]
        exps = sf.view(torch.uint8)[pages, t % tokens].long()  # [n, 4]
        scales = torch.pow(2.0, (exps - 127).float()).repeat_interleave(32, 1)
        keys = values * scales
        scores = torch.einsum("hd,td->ht", q[row].float(), keys).relu()
        out[row, :n] = (scores * weights[row].float()[:, None]).sum(0)
    return out


@cache
def _deep_select():
    if os.environ.get("ARC_HOPPER_TOPK", "deepselect") == "torch":
        return None
    try:
        from deep_select.interface import topk

        return topk
    except Exception:  # noqa: BLE001
        return None


def topk_indices(scores: torch.Tensor, k: int, end: torch.Tensor) -> torch.Tensor:
    """Top-k column indices per row among columns < end[row]; ascending, -1 for the unfilled tail (int32)."""
    select = _deep_select()
    if select is not None and scores.is_contiguous() and scores.stride(0) % 256 == 0 and k >= 256 and k % 256 == 0:
        return select(scores, k, sorted=False, end=end, indices_type=torch.int32, sorted_index=True,
                      idx_oob_fill_value=-1, return_value=False)[1]
    return topk_indices_torch(scores, k, end)


def topk_indices_torch(scores, k, end):
    columns = torch.arange(scores.shape[-1], device=scores.device)
    end = end.reshape(-1, 1).long()
    masked = scores.float().masked_fill(columns >= end, float("-inf"))
    out_k = k
    k = min(k, scores.shape[-1])
    _, picked = masked.topk(k, dim=-1, sorted=False)
    picked = torch.where(picked < end, picked, torch.iinfo(torch.int32).max)
    picked = picked.sort(-1).values
    res = torch.where(picked == torch.iinfo(torch.int32).max, -1, picked).int()
    if k < out_k:
        res = torch.nn.functional.pad(res, (0, out_k - k), value=-1)
    return res


def candidate_mask(scores: torch.Tensor, candidates: torch.Tensor, block_size: int) -> torch.Tensor:
    """CED consumer on dense logits: keep only the candidate blocks chosen by the source layer (reference
    `index_score.masked_fill(~candidates, -inf)`). candidates: [rows, topk_blocks] int32 block ids, -1 ignored."""
    rows, width = scores.shape
    blocks = (width + block_size - 1) // block_size
    keep = torch.zeros(rows, blocks + 1, dtype=torch.bool, device=scores.device)
    ids = torch.where(candidates >= 0, candidates.long(), blocks)
    keep.scatter_(1, ids, True)
    keep = keep[:, :blocks].repeat_interleave(block_size, dim=1)[:, :width]
    return scores.masked_fill_(~keep, float("-inf"))


def hopper_paged_index(indexer, hidden, query, latent, positions, capacity, cache, freqs, runtime, *, prefill=False,
                       weights=None):
    """sm90 replacement for indexer.paged_index (same inputs, same [*, topk] int32 output)."""
    from resin_models_cuda.deepseek_v41.attention import _cos_sin
    from resin_models_cuda.deepseek_v41.indexer import _projection, store_index_kv
    from resin_models_cuda.deepseek_v41.kernels import fp4_act_quant
    from resin_models_cuda.deepseek_v41.upstream.candidate_blocks import candidate_block_max

    shape = positions.shape
    metadata = runtime.get("metadata")
    if metadata is None:
        metadata = runtime["metadata"] = cache.prepare_metadata(positions)
    positions = metadata.positions
    if indexer.owns_k and indexer.layer not in runtime.get("full_index_kv_stored", ()):
        store_index_kv(indexer, latent, cache, freqs, metadata, prefill=prefill)
    q = query.reshape(-1, indexer.local_heads, indexer.head_dim).clone()
    rope_tail(q, positions.flatten(), _cos_sin(freqs), checkpoint_rounding=True)  # bit-exact with the checkpoint
    fp4_act_quant(q.view(-1, indexer.head_dim), 32, inplace=True)  # reference: fake-quant FP4, UE8M0 block 32
    raw_weights = weights if weights is not None else _projection(indexer, "weights_proj", hidden, prefill)
    weights = (raw_weights
               * (indexer.head_dim ** -0.5 * indexer.n_heads ** -0.5)).reshape(-1, indexer.local_heads)
    lengths = metadata.klen[indexer.ratio].flatten().int()
    # Size the dense logits by this call's causal capacity (static per decode graph shape, the chunk end in
    # prefill) instead of the model's 1M-token bound: every valid length is <= capacity // ratio, and columns past
    # a row's length are -inf either way, so selections are unchanged.
    width = max(min(-(-(capacity // indexer.ratio) // 1024) * 1024, indexer.max_kv_len), indexer.topk)
    if indexer.layer == indexer.candidate_source:
        width = max(width, indexer.candidate_topk * indexer.block_size)
    scores = fp4_paged_mqa_logits(q, weights.bfloat16(), cache.index_cache(indexer.layer), metadata.block_tables,
                                  lengths, width)
    if probe_enabled():  # BF16 logits (as the reference einsum) vs FP32 logits on the same FP4 q/k
        exact = fp4_paged_mqa_logits(q, weights.bfloat16(), cache.index_cache(indexer.layer), metadata.block_tables,
                                     lengths, width, out_dtype=torch.float32)
        if indexer.candidate_source < 0 or indexer.layer <= indexer.candidate_source:
            probe_selection(f"indexer_L{indexer.layer}", scores, exact, indexer.topk, lengths)
    sparse = indexer.candidate_source >= 0 and indexer.layer > indexer.candidate_source
    if sparse:
        candidates = runtime.get("candidate_blocks")
        if candidates is None:
            raise RuntimeError("CED consumer executed before its candidate source")
        scores = candidate_mask(scores, candidates, indexer.block_size)
    if indexer.layer == indexer.candidate_source:
        blocks, valid_blocks = candidate_block_max(scores, lengths, indexer.block_size)
        num_blocks = (width + indexer.block_size - 1) // indexer.block_size
        select = _deep_select()
        runtime["candidate_blocks"] = (
            topk_indices(blocks, indexer.candidate_topk, valid_blocks) if select is not None
            else topk_indices_torch(blocks[:, :num_blocks], indexer.candidate_topk, valid_blocks))
    selected = topk_indices(scores, indexer.topk, lengths)
    return selected.reshape(*shape, indexer.topk)


# ----------------------------------------------------------------------------------------------------------------
# K4: routed experts (FlashInfer SM90 W4A16 MXFP4 CUTLASS fused MoE).


@cache
def k4_kernel():
    """The MXFP4 x MXFP8 routed-expert kernel (sm90/k4_moe.py) on checkpoint-layout experts, or None.
    ARC_HOPPER_MOE=flashinfer forces the stage-1 W4A16 stand-in."""
    if os.environ.get("ARC_HOPPER_MOE", "native") != "native":
        return None
    try:
        from resin_models_cuda.deepseek_v41.sm90.k4_moe import kernel_fn

        return kernel_fn
    except Exception:  # noqa: BLE001
        return None


def native_moe(hidden, indices, weights, w13, w13_scale, w2, w2_scale, *, start):
    """RoutedExperts.local with K4: hidden [rows, 5120] -> fp32 [rows, 5120] partial over this rank's experts (EP) or
    this rank's intermediate slice of every expert (expert TP). Checkpoint numerics (MXFP8 activations, FP4 weights,
    FP32 accumulation)."""
    u8 = torch.uint8
    return k4_kernel()(hidden.bfloat16().contiguous(), indices.int().contiguous(), weights.float().contiguous(),
                       w13.view(u8), w13_scale.view(u8), w2.view(u8), w2_scale.view(u8), int(start))


def prepare_w4a16_experts(w13, w13_scale, w2, w2_scale):
    """Convert checkpoint-linear packed FP4 experts ([up | gate] rows) in place to FlashInfer's SM90 mixed-input
    layout. Returns (w13_u8, w13_scales_i32, w2_u8, w2_scales_i32) views over the same storage."""
    from flashinfer import fused_moe

    out = []
    for weight, scale in ((w13, w13_scale), (w2, w2_scale)):
        if weight.shape[-1] * 2 % 128 or weight.shape[1] % 64:
            raise ValueError("SM90 W4A16 MoE needs K % 128 == 0 and rows % 64 == 0")
        raw = weight.view(torch.uint8)
        with torch.no_grad():
            raw.copy_(fused_moe.interleave_moe_weights_for_sm90_mixed_gemm(raw, "fp4"))
            folded = fused_moe.interleave_moe_scales_for_sm90_mixed_gemm(scale.view(torch.uint8), 32)
            flat = scale.view(torch.uint8).view(-1)
            flat.copy_(folded.reshape(-1))
        out += [raw, flat.view(folded.shape).view(torch.int32)]
    return tuple(out)


def w4a16_moe(hidden, indices, weights, w13, w13_scales, w2, w2_scales, alpha, beta, limit, *, start, local,
              fake_quant_input=True, input_quant: str = "mxfp8_32"):
    """hidden [rows, dim] bf16, indices [rows, k] global expert ids, weights [rows, k] -> [rows, dim] bf16 sum over
    this rank's experts (others contribute zero)."""
    from flashinfer import fused_moe

    from resin_models_cuda.deepseek_v41.kernels import act_quant

    rows = hidden.shape[0]
    from resin_models_cuda.deepseek_v41.lane_m import flag

    # The fused prologue reproduces the checkpoint's block-32 rounding only; fidelity variants take the torch path.
    if (flag("fused_moe_prep") and fake_quant_input and input_quant == "mxfp8_32" and rows
            and hidden.shape[-1] % 1024 == 0):
        from resin_models_cuda.deepseek_v41.lane_m import moe_prep

        x, ids, scales = moe_prep(hidden.bfloat16(), indices, weights, start=start, local=local)
        output = torch.empty_like(x)
        fused_moe.cutlass_fused_moe(
            input=x, token_selected_experts=ids, token_final_scales=scales,
            fc1_expert_weights=w13, fc2_expert_weights=w2, output_dtype=torch.bfloat16, output=output,
            quant_scales=[w13_scales, w2_scales], swiglu_alpha=alpha, swiglu_beta=beta, swiglu_limit=limit,
            use_w4_group_scaling=True, use_packed_weights=False, tune_max_num_tokens=8192,
            activation_type=fused_moe.ActivationType.Swiglu, use_fused_finalize=False)
        return output
    x = hidden.bfloat16().contiguous()
    if not fake_quant_input:
        input_quant = "none"
    if rows and input_quant == "mxfp8_32":  # the checkpoint's own act_quant: E4M3 with a UE8M0 scale per 32
        x = x.clone()
        act_quant(x, 32, "ue8m0", torch.float8_e8m0fnu, inplace=True)
    elif rows and input_quant == "fp8_128":  # vLLM v0.33 on Hopper (Humming W4A8): E4M3, fp32 scale per 128
        x = fake_quant_fp8_group128(x)
    elif input_quant != "none":
        raise ValueError(f"unknown MoE input quantization {input_quant!r}")
    ids = indices.int() - start
    owned = (ids >= 0) & (ids < local)
    ids = torch.where(owned, ids, local).int().contiguous()
    scales = weights.float().masked_fill(~owned, 0).contiguous()
    output = torch.empty_like(x)
    if not rows:
        return output
    fused_moe.cutlass_fused_moe(
        input=x, token_selected_experts=ids, token_final_scales=scales,
        fc1_expert_weights=w13, fc2_expert_weights=w2, output_dtype=torch.bfloat16, output=output,
        quant_scales=[w13_scales, w2_scales], swiglu_alpha=alpha, swiglu_beta=beta, swiglu_limit=limit,
        use_w4_group_scaling=True, use_packed_weights=False, tune_max_num_tokens=8192,
        activation_type=fused_moe.ActivationType.Swiglu, use_fused_finalize=False)
    return output


def fake_quant_fp8_block32(x: torch.Tensor) -> torch.Tensor:
    """Torch form of the reference act_quant(inplace): UE8M0 power-of-two scale per 32 values, E4M3 rounding."""
    shape = x.shape
    blocks = x.float().reshape(-1, shape[-1] // 32, 32)
    amax = blocks.abs().amax(-1, keepdim=True).clamp_min(1e-4)
    scale = torch.exp2(torch.ceil(torch.log2(amax / 448.0)))
    q = (blocks / scale).clamp(-448, 448).to(torch.float8_e4m3fn).float()
    return (q * scale).reshape(shape).to(x.dtype)


def fake_quant_fp8_group128(x: torch.Tensor) -> torch.Tensor:
    """vLLM's per-token-group FP8 quantization (kFp8Dynamic128Sym): fp32 scale amax / 448 per 128 values, E4M3."""
    shape = x.shape
    groups = x.float().reshape(-1, shape[-1] // 128, 128)
    scale = groups.abs().amax(-1, keepdim=True).clamp_min(1e-10) / 448.0
    q = (groups / scale).clamp(-448, 448).to(torch.float8_e4m3fn).float()
    return (q * scale).reshape(shape).to(x.dtype)


def ref_moe_reference(hidden, indices, weights, w13, w13_scale, w2, w2_scale, *, start, limit,
                      quantize_intermediate=True):
    """inference/model.py MoE/Expert math on checkpoint-linear packed FP4 experts ([up | gate] rows, uint8 bytes,
    UE8M0 scale bytes): FP8-quantized input, BF16 GEMM outputs, clamped SwiGLU, routing weight applied before w2,
    MXFP8-quantized intermediate (when quantize_intermediate), fp32 accumulation over experts."""
    x = fake_quant_fp8_block32(hidden.bfloat16())
    out = torch.zeros(x.shape, dtype=torch.float32, device=x.device)
    local = w13.shape[0]
    inter = w13.shape[1] // 2
    for expert in range(local):
        rows, slot = torch.where(indices == expert + start)
        if not rows.numel():
            continue
        up_gate = dequantize_fp4(w13[expert], w13_scale[expert].view(torch.uint8))
        down = dequantize_fp4(w2[expert], w2_scale[expert].view(torch.uint8))
        h = (x[rows].float() @ up_gate.T).bfloat16().float()
        up, gate = h[:, :inter].clamp(-limit, limit), h[:, inter:].clamp(max=limit)
        act = (torch.nn.functional.silu(gate) * up * weights[rows, slot].float()[:, None]).bfloat16()
        if quantize_intermediate:
            act = fake_quant_fp8_block32(act)
        out.index_add_(0, rows, (act.float() @ down.T).bfloat16().float())
    return out


def dequantize_fp4(packed: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Packed e2m1 (low nibble = even element) with UE8M0 block-32 scale bytes -> fp32."""
    table = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
    lut = torch.tensor(table + [-v for v in table], device=packed.device)
    raw = packed.view(torch.uint8).long()
    values = torch.stack((lut[raw & 15], lut[(raw >> 4) & 15]), -1).flatten(-2)
    exps = scale.view(torch.uint8).long() if scale.dtype != torch.float32 else None
    factor = torch.exp2((exps - 127).float()) if exps is not None else scale
    return values * factor.repeat_interleave(32, -1)
