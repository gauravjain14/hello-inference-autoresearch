"""2-launch deterministic multi-CTA counting-sort MoE route alignment wrapper (Hopper sm_90a)."""
from __future__ import annotations

import ctypes
import hashlib
import os
import subprocess
import tempfile
from pathlib import Path

import torch

_CU_PATH = Path(__file__).with_name("prefill_align_fast.cu")
_LIB = None
_AVAILABLE: bool | None = None
_AGREED: bool | None = None
MAX_LOCAL_EXPERTS = 512
MAX_CTAS = 64


def _cache_dir() -> Path:
    base = os.environ.get("CUDA_CACHE_PATH") or os.environ.get("TRITON_CACHE_DIR") or tempfile.gettempdir()
    d = Path(base) / "resin_prefill_align_fast"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _compile_and_load() -> ctypes.CDLL:
    global _LIB
    if _LIB is not None:
        return _LIB
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError(
            "prefill_align_fast library was not compiled before CUDA graph capture; "
            "warm prefill_align_fast.available() before graph capture"
        )
    src = _CU_PATH.read_bytes()
    digest = hashlib.sha256(src).hexdigest()[:16]
    so_path = _cache_dir() / f"libprefill_align_fast_{digest}.so"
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
    lib.launch_prefill_align_fast.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_int32, ctypes.c_void_p,
    ]
    lib.launch_prefill_align_fast.restype = ctypes.c_int
    _LIB = lib
    return lib


def available() -> bool:
    global _AVAILABLE
    if _AVAILABLE is not None:
        return _AVAILABLE
    if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
        raise RuntimeError(
            "prefill_align_fast.available() called during CUDA graph capture before warming; "
            "warm prefill_align_fast.available() before graph capture"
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


def is_enabled() -> bool:
    """Capture-invariant enable check (never branches on stream capture state)."""
    if _AGREED is not None:
        return _AGREED
    from resin_models_cuda.deepseek_v41.lane_m import flag

    return flag("prefill_align_fast") and available()


def align_large(
    topk_ids: torch.Tensor,
    block_size: int,
    num_experts: int,
    expert_map: torch.Tensor,
    num_local: int,
    *,
    return_scatter_idx: bool = False,
    valid_rows=None,
    pdl: bool = False,
):
    """2-launch deterministic multi-CTA MoE alignment for numel > 2048. Bit-exact vs det_large."""
    if num_local <= 0 or num_local > MAX_LOCAL_EXPERTS:
        raise ValueError(f"num_local={num_local} out of range 1..{MAX_LOCAL_EXPERTS}")
    device = topk_ids.device
    numel = topk_ids.numel()
    top_k = int(topk_ids.shape[-1])
    max_padded = numel + num_experts * (block_size - 1)
    if numel < num_experts:
        max_padded = min(numel * block_size, max_padded)
    max_blocks = (max_padded + block_size - 1) // block_size

    if numel == 0:
        sorted_ids = torch.empty((max_padded,), dtype=torch.int32, device=device)
        expert_ids = torch.empty((max_blocks,), dtype=torch.int32, device=device)
        num_padded = torch.zeros((1,), dtype=torch.int32, device=device)
        if return_scatter_idx:
            return sorted_ids, expert_ids, num_padded, torch.empty((0, 1), dtype=torch.int32, device=device)
        return sorted_ids, expert_ids, num_padded

    num_ctas = min(MAX_CTAS, max(1, (numel + 1023) // 1024))
    # Single combined int32 workspace for sorted_ids, expert_ids, num_padded, cta_hist (+ optional scatter_idx)
    total_i32 = max_padded + max_blocks + 1 + num_ctas * num_local + (numel if return_scatter_idx else 0)
    buf = torch.empty((total_i32,), dtype=torch.int32, device=device)
    sizes = [max_padded, max_blocks, 1, num_ctas * num_local]
    if return_scatter_idx:
        sizes.append(numel)
    parts = buf.split(sizes)
    sorted_ids, expert_ids, num_padded, cta_hist = parts[:4]
    scatter_idx = parts[4].view(numel, 1) if return_scatter_idx else None
    route_local = torch.empty((numel,), dtype=torch.int16, device=device)

    vr_ptr = 0
    vr_tensor = None
    if valid_rows is not None:
        if isinstance(valid_rows, torch.Tensor):
            if valid_rows.dtype == torch.int32 and valid_rows.device == device and valid_rows.is_contiguous():
                vr_tensor = valid_rows
            else:
                vr_tensor = valid_rows.to(dtype=torch.int32, device=device).contiguous()
        else:
            vr_tensor = torch.tensor(int(valid_rows), dtype=torch.int32, device=device)
        vr_ptr = vr_tensor.data_ptr()

    topk_i32 = topk_ids if (topk_ids.dtype == torch.int32 and topk_ids.is_contiguous()) else topk_ids.to(torch.int32).contiguous()
    emap_i32 = expert_map if (expert_map.dtype == torch.int32 and expert_map.is_contiguous()) else expert_map.to(torch.int32).contiguous()
    lib = _compile_and_load()
    stream = torch.cuda.current_stream(device).cuda_stream
    rc = lib.launch_prefill_align_fast(
        topk_i32.data_ptr(),
        emap_i32.data_ptr(),
        vr_ptr,
        cta_hist.data_ptr(),
        route_local.data_ptr(),
        sorted_ids.data_ptr(),
        expert_ids.data_ptr(),
        num_padded.data_ptr(),
        scatter_idx.data_ptr() if scatter_idx is not None else 0,
        numel, num_experts, num_local, block_size,
        max_padded, max_blocks, top_k, num_ctas,
        int(bool(pdl)), stream,
    )
    if rc != 0:
        raise RuntimeError(f"launch_prefill_align_fast failed with code {rc}")
    if return_scatter_idx:
        return sorted_ids, expert_ids, num_padded, scatter_idx
    return sorted_ids, expert_ids, num_padded
