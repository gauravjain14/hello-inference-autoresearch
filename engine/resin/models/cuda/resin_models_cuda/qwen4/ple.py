"""Fused PLE n-gram hash + gather + FP8 dequantization for Qwen4 (supports UVA pinned host tables).

Qwen4's PLE n-gram table is ~20.5 GB in FP8 E4M3FN (~160M rows x 128). Keeping it in
page-locked pinned host memory (``RESIN_QWEN4_PLE_CPU_OFFLOAD=1``) frees ~19.1 GiB of
HBM (plus eliminates transient shard copies during checkpoint loading) while reading
only the looked-up 128-byte rows directly over PCIe Gen5 via CUDA Unified Virtual
Addressing (UVA):

- Decode b=1..16 fetches 2..32 KB/step (16..256 coalesced 128-byte warp reads) with
  fixed pointers, zero host syncs, and 0-ULP CUDA-graph vs eager parity.
- Prefill can overlap the gather on a dedicated side stream while layer 0 runs, since
  ``token_ids`` and ``ngram_context`` are known before layer 0.

The fused Triton kernel computes the exact same int64 SplitMix64-multiplier XOR hash,
floored remainder (``torch.remainder``), FP8->FP32 conversion, FP32 row scaling, and
round-to-nearest-even BF16 conversion as ``Qwen4NGramEmbedding.lookup``, using 64-bit
byte offsets into the >20 GB table.
"""

# No `from __future__ import annotations`: Triton's interpreter finds constexpr
# parameters only by evaluated annotation.
import ctypes
import math
import os

import torch
import triton
import triton.language as tl
from torch import Tensor

try:
    from triton.language.extra.cuda import gdc_launch_dependents, gdc_wait

    HAS_GDC = True
except ImportError:
    HAS_GDC = False

    @triton.jit
    def gdc_wait():
        pass

    @triton.jit
    def gdc_launch_dependents():
        pass

CPU_OFFLOAD_ENV = "RESIN_QWEN4_PLE_CPU_OFFLOAD"
CPU_OFFLOAD_VALUES = ("0", "1")
PDL_KERNELS = {
    "_ple_decode_ngram_kernel": ("multipliers_ptr", "head_sizes_ptr", "head_offsets_ptr"),
    "_ple_decode_fused_kernel": ("norm_key_w", "norm_query_w"),
}


def ple_cpu_offload() -> bool:
    """Whether Qwen4 keeps the PLE n-gram table in pinned host RAM (unset: off).

    Any value other than "0" or "1" is an error (never a silent default).
    """
    value = os.environ.get(CPU_OFFLOAD_ENV, "0")
    if value not in CPU_OFFLOAD_VALUES:
        raise ValueError(f"{CPU_OFFLOAD_ENV}={value!r}: expected one of {CPU_OFFLOAD_VALUES}")
    return value == "1"


def resolve_table_device_ptr(table: Tensor) -> int:
    """Return the GPU-accessible 64-bit pointer for a CUDA or pinned host PLE table.

    For pinned host tensors, validates UVA mapping via ``cuMemHostGetDevicePointer`` so
    any unmapped host buffer fails loudly at load time instead of faulting on the GPU.
    """
    if table.numel() == 0:
        raise ValueError("PLE n-gram table is empty")
    if not table.is_contiguous():
        raise ValueError("PLE n-gram table must be contiguous")
    host_ptr = int(table.data_ptr())
    if table.is_cuda:
        return host_ptr
    if not table.is_pinned():
        raise RuntimeError(
            "CPU-offloaded PLE n-gram table must be allocated in page-locked pinned memory"
        )
    # Query the CUDA driver for the UVA device pointer backing this pinned host buffer.
    try:
        try:
            from cuda.bindings import driver
        except ImportError:
            from cuda import cuda as driver  # type: ignore[no-redef]
        err, dev_ptr = driver.cuMemHostGetDevicePointer(host_ptr, 0)
        if err != driver.CUresult.CUDA_SUCCESS:
            raise RuntimeError(
                f"cuMemHostGetDevicePointer failed for pinned PLE table ({err}); "
                "host memory must be mapped for UVA zero-copy"
            )
        return int(dev_ptr)
    except ImportError:
        libcuda = ctypes.CDLL("libcuda.so.1")
        fn = libcuda.cuMemHostGetDevicePointer_v2
        fn.argtypes = [ctypes.POINTER(ctypes.c_uint64), ctypes.c_void_p, ctypes.c_uint]
        fn.restype = ctypes.c_int
        dev_ptr = ctypes.c_uint64(0)
        err = fn(ctypes.byref(dev_ptr), ctypes.c_void_p(host_ptr), ctypes.c_uint(0))
        if err != 0:
            raise RuntimeError(
                f"cuMemHostGetDevicePointer_v2 failed for pinned PLE table (err={err}); "
                "host memory must be mapped for UVA zero-copy"
            )
        return int(dev_ptr.value)


@triton.jit(
    do_not_specialize=(
        "table_ptr",
        "tokens",
        "seq_len",
        "c_sb",
        "c_st",
        "p_sb",
        "p_st",
        "s_sb",
        "s_st",
        "rows_per_scale",
    )
)
def _ple_ngram_gather_dequant_kernel(
    table_ptr,
    row_scales_ptr,
    multipliers_ptr,
    head_sizes_ptr,
    head_offsets_ptr,
    cur_ptr,
    prev_ptr,
    sec_ptr,
    out_ptr,
    tokens,
    seq_len,
    c_sb,
    c_st,
    p_sb,
    p_st,
    s_sb,
    s_st,
    rows_per_scale,
    HEADS_PER_NGRAM: tl.constexpr,
    HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    IS_FP8: tl.constexpr,
    HAS_SCALES: tl.constexpr,
):
    tok = tl.program_id(0).to(tl.int64)
    head = tl.program_id(1).to(tl.int64)
    if tok >= tokens:
        return

    b = tok // seq_len
    t = tok % seq_len

    c = tl.load(cur_ptr + b * c_sb + t * c_st).to(tl.int64)
    p = tl.load(prev_ptr + b * p_sb + t * p_st).to(tl.int64)
    m0 = tl.load(multipliers_ptr + 0).to(tl.int64)
    m1 = tl.load(multipliers_ptr + 1).to(tl.int64)
    mixed = (c * m0) ^ (p * m1)
    if head >= HEADS_PER_NGRAM:
        s = tl.load(sec_ptr + b * s_sb + t * s_st).to(tl.int64)
        m2 = tl.load(multipliers_ptr + 2).to(tl.int64)
        mixed = mixed ^ (s * m2)

    hs = tl.load(head_sizes_ptr + head).to(tl.int64)
    ho = tl.load(head_offsets_ptr + head).to(tl.int64)
    rem = mixed % hs
    rem = tl.where(rem < 0, rem + hs, rem)
    row_id = rem + ho

    cols = tl.arange(0, HEAD_DIM).to(tl.int64)
    # 64-bit element offset: the FP8 table is >20 GB (>2^31 bytes).
    # Cast the scalar base address once so LLVM sees a contiguous row GEP and vectorizes the 128B load.
    row_base = row_id * HEAD_DIM
    if IS_FP8:
        base = tl.cast(table_ptr, tl.pointer_type(tl.float8e4nv))
        vals = tl.load(base + row_base + cols).to(tl.float32)
    else:
        base = tl.cast(table_ptr, tl.pointer_type(tl.bfloat16))
        vals = tl.load(base + row_base + cols).to(tl.float32)

    if HAS_SCALES:
        scale = tl.load(row_scales_ptr + (row_id // rows_per_scale)).to(tl.float32)
        vals = vals * scale

    out_offset = (tok * HEADS + head) * HEAD_DIM + cols
    tl.store(out_ptr + out_offset, vals.to(tl.bfloat16))


def ple_ngram_gather_dequant(
    current: Tensor,
    previous: Tensor,
    second: Tensor,
    *,
    table: Tensor,
    table_device_ptr: int,
    row_scales: Tensor,
    rows_per_scale: int,
    multipliers: Tensor,
    head_sizes: Tensor,
    head_offsets: Tensor,
    heads_per_ngram: int,
    out: Tensor | None = None,
) -> Tensor:
    """Fused n-gram hash + UVA/HBM gather + FP8->BF16 dequantization.

    ``current``, ``previous``, ``second``: int64 CUDA tensors of shape ``[B, T]``
    (arbitrary 2D strides supported, so non-contiguous ``ngram_token_shifts`` slices
    need no copy). Returns contiguous ``[B, T, heads * head_dim]`` BF16 on CUDA.
    """
    if not (current.is_cuda and previous.is_cuda and second.is_cuda):
        raise ValueError("ple_ngram_gather_dequant requires CUDA token index tensors")
    if current.ndim != 2 or previous.shape != current.shape or second.shape != current.shape:
        raise ValueError(
            f"expected matching 2D [B, T] token tensors, got "
            f"{tuple(current.shape)}, {tuple(previous.shape)}, {tuple(second.shape)}"
        )
    if current.dtype != torch.long or previous.dtype != torch.long or second.dtype != torch.long:
        raise ValueError("ple_ngram_gather_dequant requires int64 token index tensors")
    if table.ndim != 2 or not table.is_contiguous():
        raise ValueError(f"PLE table must be contiguous 2D, got shape {tuple(table.shape)}")
    is_fp8 = table.dtype == torch.float8_e4m3fn
    if not (is_fp8 or table.dtype == torch.bfloat16):
        raise ValueError(f"unsupported PLE table dtype {table.dtype}")
    if table_device_ptr <= 0:
        raise ValueError("PLE table device pointer must be a positive address")
    heads = int(head_sizes.numel())
    if heads != 2 * heads_per_ngram or int(head_offsets.numel()) != heads:
        raise ValueError(
            f"head metadata mismatch: heads_per_ngram={heads_per_ngram}, "
            f"head_sizes={tuple(head_sizes.shape)}, head_offsets={tuple(head_offsets.shape)}"
        )
    if int(multipliers.numel()) != 3:
        raise ValueError(f"expected 3 n-gram multipliers, got {tuple(multipliers.shape)}")
    head_dim = int(table.shape[1])
    if head_dim <= 0 or (head_dim & (head_dim - 1)):
        raise ValueError(f"PLE head_dim must be a positive power of two, got {head_dim}")
    has_scales = rows_per_scale > 0
    if has_scales and (not row_scales.is_cuda or row_scales.numel() == 0):
        raise ValueError("FP8 PLE lookup requires non-empty CUDA row_scales")

    batch, seq_len = current.shape
    embed_dim = heads * head_dim
    if out is None:
        out = torch.empty((batch, seq_len, embed_dim), dtype=torch.bfloat16, device=current.device)
    else:
        if (
            out.shape != (batch, seq_len, embed_dim)
            or out.dtype != torch.bfloat16
            or out.device != current.device
            or not out.is_contiguous()
        ):
            raise ValueError("ple_ngram_gather_dequant out buffer has wrong shape/dtype/device/layout")

    tokens = batch * seq_len
    if tokens == 0:
        return out

    scales_arg = row_scales if has_scales else current
    # 1 warp (32 threads) per (token, head): for head_dim=128 FP8, each warp issues one
    # coalesced 128-byte load (one cache line / PCIe TLP) and two 128-byte BF16 stores.
    num_warps = 1 if head_dim <= 128 else 2
    _ple_ngram_gather_dequant_kernel[(tokens, heads)](
        table_device_ptr,
        scales_arg,
        multipliers,
        head_sizes,
        head_offsets,
        current,
        previous,
        second,
        out,
        tokens,
        seq_len,
        current.stride(0),
        current.stride(1),
        previous.stride(0),
        previous.stride(1),
        second.stride(0),
        second.stride(1),
        max(rows_per_scale, 1),
        HEADS_PER_NGRAM=heads_per_ngram,
        HEADS=heads,
        HEAD_DIM=head_dim,
        IS_FP8=is_fp8,
        HAS_SCALES=has_scales,
        num_warps=num_warps,
    )
    return out


@triton.jit
def _round_bf16(x):
    bits = x.to(tl.uint32, bitcast=True)
    bits = (bits + 0x7FFF + ((bits >> 16) & 1)) & 0xFFFF0000
    return tl.where(x != x, x, bits.to(tl.float32, bitcast=True))


@triton.jit(
    do_not_specialize=(
        "table_ptr",
        "ctx_s0",
        "ctx_s1",
        "eos",
        "rows_per_scale",
    )
)
def _ple_decode_ngram_kernel(
    table_ptr,
    row_scales_ptr,
    multipliers_ptr,
    head_sizes_ptr,
    head_offsets_ptr,
    token_ids_ptr,
    ngram_context_ptr,
    read_slabs_ptr,
    read_slots_ptr,
    out_ptr,
    ctx_s0,
    ctx_s1,
    eos,
    rows_per_scale,
    HEADS_PER_NGRAM: tl.constexpr,
    HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    IS_FP8: tl.constexpr,
    HAS_SCALES: tl.constexpr,
    USE_PDL: tl.constexpr,
    IS_RAW_PTR: tl.constexpr = True,
):
    """Single-token decode n-gram shift + hash + UVA/HBM gather + FP8 dequant (no context write race)."""
    row = tl.program_id(0).to(tl.int64)
    head = tl.program_id(1).to(tl.int64)
    # Constant hash parameters only: loaded before gdc_wait (qwen4/pdl.py).
    m0 = tl.load(multipliers_ptr + 0).to(tl.int64)
    m1 = tl.load(multipliers_ptr + 1).to(tl.int64)
    m2 = tl.load(multipliers_ptr + 2).to(tl.int64)
    hs = tl.load(head_sizes_ptr + head).to(tl.int64)
    ho = tl.load(head_offsets_ptr + head).to(tl.int64)
    if USE_PDL:
        gdc_wait()
    c = tl.load(token_ids_ptr + row).to(tl.int64)
    r_slab = tl.load(read_slabs_ptr + row).to(tl.int64)
    r_slot = tl.load(read_slots_ptr + row).to(tl.int64)
    ctx_base = r_slab * ctx_s0 + r_slot * ctx_s1
    p = tl.load(ngram_context_ptr + ctx_base + 1).to(tl.int64)
    mixed = (c * m0) ^ (p * m1)
    if head >= HEADS_PER_NGRAM:
        s0 = tl.load(ngram_context_ptr + ctx_base + 0).to(tl.int64)
        s = tl.where(p == eos, eos, s0)
        mixed = mixed ^ (s * m2)
    if USE_PDL:
        gdc_launch_dependents()
    rem = mixed % hs
    rem = tl.where(rem < 0, rem + hs, rem)
    row_id = rem + ho

    cols = tl.arange(0, HEAD_DIM).to(tl.int64)
    row_base = row_id * HEAD_DIM
    if IS_RAW_PTR:
        if IS_FP8:
            base = tl.cast(table_ptr, tl.pointer_type(tl.float8e4nv))
            vals = tl.load(base + row_base + cols).to(tl.float32)
        else:
            base = tl.cast(table_ptr, tl.pointer_type(tl.bfloat16))
            vals = tl.load(base + row_base + cols).to(tl.float32)
    else:
        vals = tl.load(table_ptr + row_base + cols).to(tl.float32)
    if HAS_SCALES:
        scale = tl.load(row_scales_ptr + (row_id // rows_per_scale)).to(tl.float32)
        vals = vals * scale
    tl.store(out_ptr + (row * HEADS + head) * HEAD_DIM + cols, _round_bf16(vals).to(out_ptr.dtype.element_ty))


@triton.jit(
    do_not_specialize=(
        "logits_stride",
        "kv_stride",
        "conv_s0",
        "conv_s1",
        "ctx_s0",
        "ctx_s1",
    )
)
def _ple_decode_fused_kernel(
    hyper_ptr,
    pending_out_ptr,
    pending_logits_ptr,
    logits_stride,
    kv_ptr,
    kv_stride,
    norm_key_w,
    norm_query_w,
    norm_conv_w,
    conv_w,
    conv_states_ptr,
    read_slabs_ptr,
    read_slots_ptr,
    write_slabs_ptr,
    write_slots_ptr,
    token_ids_ptr,
    ngram_context_ptr,
    hyper_out_ptr,
    conv_s0,
    conv_s1,
    ctx_s0,
    ctx_s1,
    eps,
    inv_sqrt_hidden,
    HIDDEN: tl.constexpr,
    STREAMS: tl.constexpr,
    INJECT: tl.constexpr,
    UPDATE_CONTEXT: tl.constexpr,
    USE_PDL: tl.constexpr,
):
    """Fused PLE decode: apply_pending + 3 group RMSNorms + dot/sqrt-sign/sigmoid gate + dilated conv1d+SiLU + residual add."""
    row = tl.program_id(0).to(tl.int64)
    stream = tl.program_id(1).to(tl.int64)
    cols = tl.arange(0, HIDDEN)
    WIDTH: tl.constexpr = STREAMS * HIDDEN
    ch_off = stream * HIDDEN + cols
    # Weights only: loaded before gdc_wait (qwen4/pdl.py).
    wk = 1.0 + tl.load(norm_key_w + ch_off).to(tl.float32)
    wq = 1.0 + tl.load(norm_query_w + ch_off).to(tl.float32)
    if USE_PDL:
        gdc_wait()

    h_off = row * WIDTH + ch_off
    h = tl.load(hyper_ptr + h_off)
    if INJECT:
        raw_l = tl.load(pending_logits_ptr + row * logits_stride + stream).to(tl.float32)
        scaled_l = _round_bf16(raw_l / STREAMS)
        gate_inj = _round_bf16(1.0 / (1.0 + tl.exp(-scaled_l))) * 2.0
        blk = tl.load(pending_out_ptr + row * HIDDEN + cols).to(tl.float32)
        h = _round_bf16(h.to(tl.float32) + _round_bf16(blk * gate_inj)).to(hyper_ptr.dtype.element_ty)

    # norm_query(h)
    hf = h.to(tl.float32)
    inv_q = tl.rsqrt(tl.sum(hf * hf, axis=0) / HIDDEN + eps)
    q = _round_bf16(hf * inv_q * wq)

    # norm_key(key) from merged [key | value] GEMM output
    kv_row = kv_ptr + row * kv_stride
    k_raw = tl.load(kv_row + ch_off).to(tl.float32)
    inv_k = tl.rsqrt(tl.sum(k_raw * k_raw, axis=0) / HIDDEN + eps)
    k = _round_bf16(k_raw * inv_k * wk)

    # gate = sigmoid(sqrt(clamp_min(|sum(bf16(k*q)) / sqrt(H)|, 1e-6)) * sign(...))
    dot = _round_bf16(tl.sum(_round_bf16(k * q), axis=0))
    gate_raw = _round_bf16(dot * inv_sqrt_hidden)
    gate_abs = tl.maximum(tl.abs(gate_raw), 1e-6)
    gate_sign = tl.where(gate_raw > 0.0, 1.0, tl.where(gate_raw < 0.0, -1.0, 0.0))
    gate_signed = _round_bf16(_round_bf16(tl.sqrt(gate_abs)) * gate_sign)
    sig_gate = _round_bf16(1.0 / (1.0 + tl.exp(-gate_signed)))

    val = tl.load(kv_row + WIDTH + cols).to(tl.float32)
    gated = _round_bf16(sig_gate * val)

    # norm_conv(gated)
    wc = 1.0 + tl.load(norm_conv_w + ch_off).to(tl.float32)
    inv_c = tl.rsqrt(tl.sum(gated * gated, axis=0) / HIDDEN + eps)
    gn = _round_bf16(gated * inv_c * wc)
    gn_out = gn.to(conv_states_ptr.dtype.element_ty)

    # Dilated depthwise conv1d (kernel_size=4, dilation=3, state_len=9) + SiLU + residual add
    r_slab = tl.load(read_slabs_ptr + row).to(tl.int64)
    r_slot = tl.load(read_slots_ptr + row).to(tl.int64)
    w_slab = tl.load(write_slabs_ptr + row).to(tl.int64)
    w_slot = tl.load(write_slots_ptr + row).to(tl.int64)
    r_base = conv_states_ptr + r_slab * conv_s0 + r_slot * conv_s1 + ch_off * 9
    w_base = conv_states_ptr + w_slab * conv_s0 + w_slot * conv_s1 + ch_off * 9

    s0 = tl.load(r_base + 0)
    s3 = tl.load(r_base + 3)
    s6 = tl.load(r_base + 6)
    cw0 = tl.load(conv_w + ch_off * 4 + 0).to(tl.float32)
    cw1 = tl.load(conv_w + ch_off * 4 + 1).to(tl.float32)
    cw2 = tl.load(conv_w + ch_off * 4 + 2).to(tl.float32)
    cw3 = tl.load(conv_w + ch_off * 4 + 3).to(tl.float32)
    conv_acc = s0.to(tl.float32) * cw0 + s3.to(tl.float32) * cw1 + s6.to(tl.float32) * cw2 + gn * cw3
    conv_bf16 = _round_bf16(conv_acc)
    convolved = _round_bf16(conv_bf16 / (1.0 + tl.exp(-conv_bf16)))
    added = _round_bf16(gated + convolved)
    tl.store(hyper_out_ptr + h_off, _round_bf16(hf + added).to(hyper_out_ptr.dtype.element_ty))

    # Shift the 9-element conv state window safely (even when read == write).
    s1 = tl.load(r_base + 1)
    s2 = tl.load(r_base + 2)
    s4 = tl.load(r_base + 4)
    s5 = tl.load(r_base + 5)
    s7 = tl.load(r_base + 7)
    s8 = tl.load(r_base + 8)
    tl.debug_barrier()
    tl.store(w_base + 0, s1)
    tl.store(w_base + 1, s2)
    tl.store(w_base + 2, s3)
    tl.store(w_base + 3, s4)
    tl.store(w_base + 4, s5)
    tl.store(w_base + 5, s6)
    tl.store(w_base + 6, s7)
    tl.store(w_base + 7, s8)
    tl.store(w_base + 8, gn_out)

    # Update n-gram token history [prev, cur] after _ple_decode_ngram_kernel has finished.
    if UPDATE_CONTEXT and stream == 0:
        r_ctx = r_slab * ctx_s0 + r_slot * ctx_s1
        w_ctx = w_slab * ctx_s0 + w_slot * ctx_s1
        prev_tok = tl.load(ngram_context_ptr + r_ctx + 1)
        cur_tok = tl.load(token_ids_ptr + row)
        tl.debug_barrier()
        tl.store(ngram_context_ptr + w_ctx + 0, prev_tok)
        tl.store(ngram_context_ptr + w_ctx + 1, cur_tok)
    if USE_PDL:
        gdc_launch_dependents()


def ple_decode_ngram_lookup(
    token_ids: Tensor,
    ngram_context: Tensor,
    read_slabs: Tensor,
    read_slots: Tensor,
    *,
    eos: int,
    table: Tensor,
    table_device_ptr: int,
    row_scales: Tensor,
    rows_per_scale: int,
    multipliers: Tensor,
    head_sizes: Tensor,
    head_offsets: Tensor,
    heads_per_ngram: int,
    pdl: bool = False,
    interpreted: bool = False,
) -> Tensor:
    """Single-token decode n-gram lookup reading ``ngram_context`` directly from the state arena."""
    if (not token_ids.is_cuda and not interpreted) or token_ids.ndim != 1:
        raise ValueError(f"ple_decode_ngram_lookup expects 1D CUDA token_ids, got {token_ids.shape}")
    if ngram_context.ndim != 3 or ngram_context.shape[2] != 2 or ngram_context.stride(2) != 1:
        raise ValueError(f"invalid ngram_context shape/stride {ngram_context.shape}/{ngram_context.stride()}")
    if table.ndim != 2 or not table.is_contiguous():
        raise ValueError(f"PLE table must be contiguous 2D, got {table.shape}")
    is_fp8 = table.dtype == torch.float8_e4m3fn
    if interpreted and table.dtype == torch.float32:
        pass
    elif not (is_fp8 or table.dtype == torch.bfloat16):
        raise ValueError(f"unsupported PLE table dtype {table.dtype}")
    if not interpreted and table_device_ptr <= 0:
        raise ValueError("PLE table device pointer must be positive")
    heads = int(head_sizes.numel())
    head_dim = int(table.shape[1])
    if heads != 2 * heads_per_ngram or head_dim & (head_dim - 1):
        raise ValueError(f"invalid PLE head geometry heads={heads} head_dim={head_dim}")
    has_scales = rows_per_scale > 0
    rows = token_ids.shape[0]
    out_dtype = torch.float32 if (interpreted and table.dtype == torch.float32) else torch.bfloat16
    out = torch.empty((rows, heads * head_dim), dtype=out_dtype, device=token_ids.device)
    if rows == 0:
        return out
    use_pdl = bool(pdl and not interpreted)
    if use_pdl and not HAS_GDC:
        raise RuntimeError("ple_decode_ngram_lookup pdl=True requires Triton gdc_wait")
    launch = {"launch_pdl": True} if use_pdl else {}
    scales_arg = row_scales if has_scales else token_ids
    table_arg = table if interpreted else table_device_ptr
    num_warps = 1 if head_dim <= 128 else 2
    _ple_decode_ngram_kernel[(rows, heads)](
        table_arg,
        scales_arg,
        multipliers,
        head_sizes,
        head_offsets,
        token_ids,
        ngram_context,
        read_slabs,
        read_slots,
        out,
        ngram_context.stride(0),
        ngram_context.stride(1),
        int(eos),
        max(rows_per_scale, 1),
        HEADS_PER_NGRAM=heads_per_ngram,
        HEADS=heads,
        HEAD_DIM=head_dim,
        IS_FP8=is_fp8,
        HAS_SCALES=has_scales,
        USE_PDL=use_pdl,
        IS_RAW_PTR=not interpreted,
        num_warps=num_warps,
        **launch,
    )
    return out


def ple_decode_fused(
    hyper: Tensor,
    pending: tuple[Tensor, Tensor] | None,
    kv: Tensor,
    norm_key_w: Tensor,
    norm_query_w: Tensor,
    norm_conv_w: Tensor,
    conv_w: Tensor,
    ple_conv_states: Tensor,
    read_slabs: Tensor,
    read_slots: Tensor,
    write_slabs: Tensor,
    write_slots: Tensor,
    *,
    eps: float,
    streams: int,
    token_ids: Tensor | None = None,
    ngram_context: Tensor | None = None,
    pdl: bool = False,
    interpreted: bool = False,
) -> Tensor:
    """Fused PLE decode kernel: returns updated ``hyper`` [B, streams*hidden] and updates conv/ngram states in arena."""
    if (not hyper.is_cuda and not interpreted) or hyper.ndim != 2 or not hyper.is_contiguous():
        raise ValueError(f"ple_decode_fused expects contiguous 2D CUDA hyper, got {hyper.shape} {hyper.dtype}")
    if interpreted and hyper.dtype == kv.dtype == ple_conv_states.dtype == torch.float32:
        pass
    elif hyper.dtype != torch.bfloat16 or kv.dtype != torch.bfloat16:
        raise ValueError(f"ple_decode_fused expects BF16 hyper/kv, got {hyper.dtype}/{kv.dtype}")
    rows, width = hyper.shape
    hidden = width // streams
    if hidden * streams != width or hidden & (hidden - 1):
        raise ValueError(f"unsupported PLE geometry width={width} streams={streams}")
    if kv.shape != (rows, width + hidden) or kv.stride(1) != 1:
        raise ValueError(f"ple_decode_fused expects kv [{rows}, {width + hidden}], got {kv.shape}")
    if conv_w.ndim != 3 or conv_w.shape != (width, 1, 4) or not conv_w.is_contiguous():
        raise ValueError(f"ple_decode_fused expects conv_w [{width}, 1, 4], got {conv_w.shape}")
    if (
        ple_conv_states.ndim != 5
        or ple_conv_states.shape[2] != 1
        or ple_conv_states.shape[3] != width
        or ple_conv_states.shape[4] != 9
        or ple_conv_states.stride(4) != 1
        or ple_conv_states.stride(3) != 9
    ):
        raise ValueError(f"unexpected ple_conv_states layout {ple_conv_states.shape}/{ple_conv_states.stride()}")
    if pending is None:
        pending_out, pending_logits, logits_stride = hyper, hyper, 0
    else:
        pending_out, pending_logits = pending
        if pending_out.shape != (rows, hidden) or not pending_out.is_contiguous():
            raise ValueError(f"pending_out must be contiguous [{rows}, {hidden}]")
        if pending_logits.shape != (rows, streams) or pending_logits.stride(-1) != 1:
            raise ValueError(f"pending_logits must be [{rows}, {streams}] with unit column stride")
        logits_stride = pending_logits.stride(0)
    update_context = token_ids is not None and ngram_context is not None
    if update_context:
        assert token_ids is not None and ngram_context is not None
        if ngram_context.ndim != 3 or ngram_context.shape[2] != 2 or ngram_context.stride(2) != 1:
            raise ValueError("invalid ngram_context layout")
        ctx_s0, ctx_s1 = ngram_context.stride(0), ngram_context.stride(1)
        tok_arg, ctx_arg = token_ids, ngram_context
    else:
        ctx_s0, ctx_s1 = 0, 0
        tok_arg, ctx_arg = read_slabs, read_slabs
    hyper_out = torch.empty_like(hyper)
    if rows == 0:
        return hyper_out
    use_pdl = bool(pdl and not interpreted)
    if use_pdl and not HAS_GDC:
        raise RuntimeError("ple_decode_fused pdl=True requires Triton gdc_wait")
    launch = {"launch_pdl": True} if use_pdl else {}
    _ple_decode_fused_kernel[(rows, streams)](
        hyper,
        pending_out,
        pending_logits,
        logits_stride,
        kv,
        kv.stride(0),
        norm_key_w,
        norm_query_w,
        norm_conv_w,
        conv_w,
        ple_conv_states,
        read_slabs,
        read_slots,
        write_slabs,
        write_slots,
        tok_arg,
        ctx_arg,
        hyper_out,
        ple_conv_states.stride(0),
        ple_conv_states.stride(1),
        ctx_s0,
        ctx_s1,
        eps,
        1.0 / math.sqrt(hidden),
        HIDDEN=hidden,
        STREAMS=streams,
        INJECT=pending is not None,
        UPDATE_CONTEXT=update_context,
        USE_PDL=use_pdl,
        num_warps=8,
        **launch,
    )
    return hyper_out


__all__ = [
    "CPU_OFFLOAD_ENV",
    "CPU_OFFLOAD_VALUES",
    "PDL_KERNELS",
    "ple_cpu_offload",
    "ple_decode_fused",
    "ple_decode_ngram_lookup",
    "ple_ngram_gather_dequant",
    "resolve_table_device_ptr",
]
