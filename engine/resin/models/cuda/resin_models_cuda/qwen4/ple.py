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
import os

import torch
import triton
import triton.language as tl
from torch import Tensor

CPU_OFFLOAD_ENV = "RESIN_QWEN4_PLE_CPU_OFFLOAD"
CPU_OFFLOAD_VALUES = ("0", "1")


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


__all__ = [
    "CPU_OFFLOAD_ENV",
    "CPU_OFFLOAD_VALUES",
    "ple_cpu_offload",
    "ple_ngram_gather_dequant",
    "resolve_table_device_ptr",
]
