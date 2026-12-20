"""Hopper sm_90a exact block-32 FP8 WGMMA wrapper (JIT nvcc + ctypes, CUDA-graph safe, PDL-ready)."""
from __future__ import annotations

import ctypes
import hashlib
import os
import subprocess
import tempfile
from pathlib import Path

import torch

_CU_PATH = Path(__file__).with_name("block32_fp8_wgmma.cu")
_LIB = None
_AVAILABLE: bool | None = None
_AGREED: bool | None = None
_OTF_AGREED: bool | None = None


def _cache_dir() -> Path:
    base = os.environ.get("CUDA_CACHE_PATH") or os.environ.get("TRITON_CACHE_DIR") or tempfile.gettempdir()
    d = Path(base) / "resin_block32_fp8_wgmma"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _compile_and_load() -> ctypes.CDLL:
    global _LIB
    if _LIB is not None:
        return _LIB
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError(
            "block32_fp8_wgmma library was not compiled before CUDA graph capture; "
            "warm block32_fp8_wgmma.available() before graph capture"
        )
    src = _CU_PATH.read_bytes()
    digest = hashlib.sha256(src).hexdigest()[:16]
    so_path = _cache_dir() / f"libblock32_fp8_wgmma_{digest}.so"
    if not so_path.exists():
        tmp = so_path.with_name(f"{so_path.name}.{os.getpid()}.tmp.so")
        nvcc = os.environ.get("NVCC", "/usr/local/cuda/bin/nvcc")
        if not Path(nvcc).exists():
            nvcc = "nvcc"
        cmd = [
            nvcc,
            "-O3",
            "-std=c++17",
            "-arch=sm_90a",
            "--shared",
            "-Xcompiler", "-fPIC",
            str(_CU_PATH),
            "-o", str(tmp),
            "-lcuda",
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if res.returncode != 0:
            raise RuntimeError(f"nvcc failed ({res.returncode}):\n{res.stderr}\n{res.stdout}")
        try:
            tmp.replace(so_path)
        except OSError:
            if not so_path.exists():
                raise
    lib = ctypes.CDLL(str(so_path))
    lib.launch_act_quant_bf16_to_fp8_ue8m0.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_void_p,
    ]
    lib.launch_act_quant_bf16_to_fp8_ue8m0.restype = ctypes.c_int
    lib.launch_block32_fp8_wgmma.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
    ]
    lib.launch_block32_fp8_wgmma.restype = ctypes.c_int
    lib.launch_dequant_weight_fp8_to_bf16.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
    ]
    lib.launch_dequant_weight_fp8_to_bf16.restype = ctypes.c_int
    _LIB = lib
    return lib


def available() -> bool:
    global _AVAILABLE
    if _AVAILABLE is not None:
        return _AVAILABLE
    if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
        raise RuntimeError(
            "block32_fp8_wgmma.available() called during CUDA graph capture before warming; "
            "warm block32_fp8_wgmma.available() before graph capture"
        )
    try:
        if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 9:
            _AVAILABLE = False
            return False
        _compile_and_load()
        _AVAILABLE = True
    except Exception:  # noqa: BLE001
        _AVAILABLE = False
    return _AVAILABLE


def set_agreed(enabled: bool | None) -> None:
    global _AGREED
    _AGREED = enabled


def set_otf_agreed(enabled: bool | None) -> None:
    global _OTF_AGREED
    _OTF_AGREED = enabled


def is_enabled() -> bool:
    """Capture-invariant enable check (never branches on stream capture state)."""
    if _AGREED is not None:
        return _AGREED
    from resin_models_cuda.deepseek_v41.lane_m import flag

    return flag("fp8_prefill_wgmma") and available()


def otf_dequant_enabled() -> bool:
    """Capture-invariant enable check for on-the-fly CUDA FP8->BF16 prefill weight dequant."""
    if _OTF_AGREED is not None:
        return _OTF_AGREED
    from resin_models_cuda.deepseek_v41.lane_m import flag

    return flag("fp8_prefill_otf_bf16") and available()


def act_quant(x: torch.Tensor, *, pdl: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
    """BF16 [M, K] -> (q [M, K] float8_e4m3fn, sx_col [K//32, M] uint8 UE8M0)."""
    if x.ndim != 2 or x.dtype != torch.bfloat16:
        raise ValueError(f"act_quant expects 2D BF16 tensor, got {tuple(x.shape)} {x.dtype}")
    m, k = x.shape
    if k % 32 != 0:
        raise ValueError(f"K={k} must be divisible by 32")
    if (x.data_ptr() & 7) != 0:
        x = x.clone(memory_format=torch.contiguous_format)
    elif x.stride(1) != 1 or (x.stride(0) * 2) % 8 != 0:
        x = x.contiguous()
    q = torch.empty((m, k), dtype=torch.float8_e4m3fn, device=x.device)
    sx_col = torch.empty((k // 32, m), dtype=torch.uint8, device=x.device)
    if m == 0:
        return q, sx_col
    lib = _compile_and_load()
    stream = torch.cuda.current_stream(x.device).cuda_stream
    rc = lib.launch_act_quant_bf16_to_fp8_ue8m0(
        x.data_ptr(), q.data_ptr(), sx_col.data_ptr(),
        m, k, x.stride(0), int(bool(pdl)), stream,
    )
    if rc != 0:
        raise RuntimeError(f"launch_act_quant_bf16_to_fp8_ue8m0 failed with code {rc}")
    return q, sx_col


def gemm_prequant(
    q_x: torch.Tensor,
    sx_col: torch.Tensor,
    w: torch.Tensor,
    sw_row: torch.Tensor,
    *,
    out: torch.Tensor | None = None,
    num_sms: int | None = None,
    pdl: bool = False,
) -> torch.Tensor:
    """q_x [M, K] e4m3 + sx_col [K//32, M] uint8 @ w [N, K] e4m3 + sw_row [ceil(N/32), K//32] uint8 -> out [M, N] BF16."""
    if q_x.ndim != 2 or w.ndim != 2:
        raise ValueError(f"expected 2D q_x and w, got {tuple(q_x.shape)} and {tuple(w.shape)}")
    m, k = q_x.shape
    n = w.shape[0]
    if k % 32 != 0 or w.shape != (n, k) or q_x.dtype != torch.float8_e4m3fn or w.dtype != torch.float8_e4m3fn:
        raise ValueError("shape or dtype mismatch for block32 FP8 WGMMA")
    if sx_col.shape != (k // 32, m) or sx_col.dtype != torch.uint8:
        raise ValueError(f"sx_col shape/dtype mismatch: {tuple(sx_col.shape)} {sx_col.dtype}")
    if sw_row.shape != ((n + 31) // 32, k // 32) or sw_row.dtype != torch.uint8:
        raise ValueError(f"sw_row shape/dtype mismatch: {tuple(sw_row.shape)} {sw_row.dtype}")
    if not (q_x.device == w.device == sx_col.device == sw_row.device):
        raise ValueError("all inputs to block32 FP8 WGMMA must reside on the same CUDA device")
    if (q_x.data_ptr() & 15) != 0:
        q_x = q_x.clone(memory_format=torch.contiguous_format)
    elif not q_x.is_contiguous():
        q_x = q_x.contiguous()
    if (w.data_ptr() & 15) != 0:
        w = w.clone(memory_format=torch.contiguous_format)
    elif not w.is_contiguous():
        w = w.contiguous()
    if not sx_col.is_contiguous():
        sx_col = sx_col.contiguous()
    if not sw_row.is_contiguous():
        sw_row = sw_row.contiguous()
    if out is None:
        out = torch.empty((m, n), dtype=torch.bfloat16, device=q_x.device)
    else:
        if (out.shape != (m, n) or out.dtype != torch.bfloat16
                or out.device != q_x.device or not out.is_contiguous()):
            raise ValueError(f"invalid out tensor: {tuple(out.shape)} {out.dtype} contig={out.is_contiguous()}")
    if m == 0:
        return out
    lib = _compile_and_load()
    sms = num_sms or torch.cuda.get_device_properties(q_x.device).multi_processor_count
    stream = torch.cuda.current_stream(q_x.device).cuda_stream
    rc = lib.launch_block32_fp8_wgmma(
        q_x.data_ptr(), sx_col.data_ptr(), w.data_ptr(), sw_row.data_ptr(), out.data_ptr(),
        m, n, k, sms, int(bool(pdl)), stream,
    )
    if rc != 0:
        raise RuntimeError(f"launch_block32_fp8_wgmma failed with code {rc}")
    return out


def dequant_weight_bf16(
    w: torch.Tensor,
    sw_row: torch.Tensor,
    *,
    out: torch.Tensor | None = None,
    pdl: bool = False,
) -> torch.Tensor:
    """Vectorized 128-bit FP8 E4M3 + UE8M0 [32x32] -> BF16 weight dequant (PDL-ready)."""
    if w.ndim != 2 or w.dtype != torch.float8_e4m3fn:
        raise ValueError(f"dequant_weight_bf16 expects 2D e4m3 weight, got {tuple(w.shape)} {w.dtype}")
    if not w.is_cuda or not sw_row.is_cuda or sw_row.device != w.device:
        raise ValueError(f"dequant_weight_bf16 requires w and sw_row on the same CUDA device, got {w.device} and {sw_row.device}")
    n, k = w.shape
    if k % 32 != 0:
        raise ValueError(f"K={k} must be divisible by 32")
    if sw_row.shape != ((n + 31) // 32, k // 32) or sw_row.dtype != torch.uint8:
        raise ValueError(f"sw_row shape/dtype mismatch: {tuple(sw_row.shape)} {sw_row.dtype}")
    if out is None:
        out = torch.empty((n, k), dtype=torch.bfloat16, device=w.device)
    else:
        if (
            out.shape != (n, k)
            or out.dtype != torch.bfloat16
            or out.device != w.device
            or not out.is_contiguous()
            or (out.data_ptr() & 15) != 0
        ):
            raise ValueError(f"invalid out tensor for dequant_weight_bf16: {tuple(out.shape)} {out.dtype} {out.device}")
    if n == 0 or k == 0:
        return out
    if (w.data_ptr() & 15) != 0:
        w = w.clone(memory_format=torch.contiguous_format)
    elif not w.is_contiguous():
        w = w.contiguous()
    if not sw_row.is_contiguous():
        sw_row = sw_row.contiguous()
    lib = _compile_and_load()
    stream = torch.cuda.current_stream(w.device).cuda_stream
    rc = lib.launch_dequant_weight_fp8_to_bf16(
        w.data_ptr(), sw_row.data_ptr(), out.data_ptr(), n, k, int(bool(pdl)), stream,
    )
    if rc != 0:
        raise RuntimeError(f"launch_dequant_weight_fp8_to_bf16 failed with code {rc}")
    return out


def gemm(
    x: torch.Tensor,
    w: torch.Tensor,
    sw_row: torch.Tensor,
    *,
    out: torch.Tensor | None = None,
    num_sms: int | None = None,
    pdl: bool = False,
) -> torch.Tensor:
    q_x, sx_col = act_quant(x, pdl=pdl)
    return gemm_prequant(q_x, sx_col, w, sw_row, out=out, num_sms=num_sms, pdl=pdl)
