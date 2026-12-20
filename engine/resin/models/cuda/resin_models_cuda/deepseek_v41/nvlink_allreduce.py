"""Low-latency NVLink all-reduce for 4xH200 DeepSeek-V4.1 decode/verify/prefill steps.

Selected with RESIN_M_NVLINK_ALLREDUCE:
  off / 0 (default): ordinary torch.distributed.all_reduce (NCCL)
  auto / 1:          FlashInferAllReduce (MNNVL) for BF16 when rank_group is given,
                     falling back to symm_multimem, symm_oneshot/symm_twoshot, then NCCL
  symm_oneshot:      torch.ops.symm_mem.one_shot_all_reduce (NVLink P2P, fixed rank order 0..W-1)
  symm_twoshot:      torch.ops.symm_mem.two_shot_all_reduce_ (NVLink P2P, cloned out)
  symm_multimem:     torch.ops.symm_mem.multimem_one_shot_all_reduce / multimem_all_reduce_ (NVSwitch multicast)
  flashinfer:        resin.backend.cuda.parallel.FlashInferAllReduce (TRT-LLM NVLink P2P)

All layers sharing one process group reuse a single pre-allocated symmetric workspace (84 MiB by default),
initialized eagerly at weight preparation so CUDA graph capture only records device kernels.
"""

from __future__ import annotations

import math
import os
import warnings
from typing import Any

import torch
import torch.distributed as dist
from torch import Tensor

# 84 MiB default: covers up to 8,601 BF16 rows of width 5120 (including 8,192-token prefill chunks = 80 MiB)
DEFAULT_MAX_BYTES = int(os.environ.get("RESIN_M_NVLINK_AR_MAX_BYTES", str(84 * 1024 * 1024)))
_FALLBACK_MAX_BYTES = 48 * 1024 * 1024
_MULTIMEM_TWOSHOT_MIN_BYTES = 512 * 1024

_CACHE: dict[tuple, NvlinkAllReduce] = {}


def mode() -> str:
    raw = os.environ.get("RESIN_M_NVLINK_ALLREDUCE", "0").strip().lower()
    if raw in ("", "0", "false", "off", "nccl"):
        return "off"
    if raw in ("1", "true", "on", "auto"):
        return "auto"
    if raw == "symm":
        return "symm_oneshot"
    if raw in ("symm_oneshot", "symm_twoshot", "symm_multimem", "flashinfer"):
        return raw
    raise ValueError(f"RESIN_M_NVLINK_ALLREDUCE={raw!r}: unknown mode")


def _agree_equal_int(group: dist.ProcessGroup | None, device: torch.device, value: int, name: str) -> int:
    """Verify every rank in ``group`` supplied the exact same integer setting, or raise on all ranks."""
    if group is None or not dist.is_initialized():
        return value
    bounds = torch.tensor([value, -value], dtype=torch.int64, device=device)
    dist.all_reduce(bounds, op=dist.ReduceOp.MIN, group=group)
    lo, hi = int(bounds[0].item()), -int(bounds[1].item())
    if lo != hi:
        raise ValueError(f"{name} must match across ranks (got min={lo}, max={hi})")
    return lo


def _agree_all_ok(group: dist.ProcessGroup | None, device: torch.device, local_ok: bool) -> bool:
    """Return True iff every rank in ``group`` reported ``local_ok=True``."""
    if group is None or not dist.is_initialized():
        return bool(local_ok)
    flag_t = torch.tensor(1 if local_ok else 0, dtype=torch.int32, device=device)
    dist.all_reduce(flag_t, op=dist.ReduceOp.MIN, group=group)
    return bool(flag_t.item())


class NvlinkAllReduce:
    """Shared low-latency NVLink all-reduce workspace for one process group."""

    def __init__(
        self,
        group: dist.ProcessGroup,
        *,
        device: torch.device,
        dtype: torch.dtype = torch.bfloat16,
        hidden_dim: int = 5120,
        max_bytes: int = DEFAULT_MAX_BYTES,
        backend: str = "auto",
        rank_group: Any | None = None,
    ) -> None:
        self.group = group
        self.group_name = group.group_name
        self.device = torch.device(device)
        self.dtype = dtype
        self.hidden_dim = hidden_dim
        self.max_bytes = _agree_equal_int(
            group, self.device, int(max_bytes), "RESIN_M_NVLINK_AR_MAX_BYTES"
        )
        self.backend = "nccl"
        self._buf: Tensor | None = None
        self._hdl: Any | None = None
        self._flashinfer: Any | None = None

        if backend == "auto":
            # FlashInfer MNNVL handles BF16 decode/prefill with fused oneshot/twoshot kernels (no extra staging copy).
            # When FlashInfer is unavailable, prefer NVSwitch multicast (multimem) for BF16, then symm_twoshot/oneshot.
            if self.dtype == torch.bfloat16 and rank_group is not None and self._init_flashinfer(rank_group):
                return
            if self.dtype == torch.bfloat16 and self._init_symm("symm_multimem"):
                return
            if self._init_symm("symm_twoshot" if self.dtype == torch.float32 else "symm_oneshot"):
                return
            return

        if backend in ("symm_oneshot", "symm_twoshot", "symm_multimem"):
            if self._init_symm(backend):
                return
            warnings.warn(
                f"RESIN_M_NVLINK_ALLREDUCE={backend} unavailable; falling back to NCCL",
                RuntimeWarning,
                stacklevel=2,
            )
            return

        if backend == "flashinfer" and rank_group is not None:
            if self._init_flashinfer(rank_group):
                return
            warnings.warn(
                "RESIN_M_NVLINK_ALLREDUCE=flashinfer unavailable; falling back to NCCL",
                RuntimeWarning,
                stacklevel=2,
            )

    def _init_symm(self, kind: str) -> bool:
        op_name = {
            "symm_oneshot": "one_shot_all_reduce",
            "symm_twoshot": "two_shot_all_reduce_",
            "symm_multimem": "multimem_one_shot_all_reduce",
        }[kind]
        symm_mem = None
        local_avail = False
        try:
            import torch.distributed._symmetric_memory as _symm_mem

            symm_mem = _symm_mem
            local_avail = hasattr(torch.ops, "symm_mem") and hasattr(torch.ops.symm_mem, op_name)
        except Exception as exc:  # noqa: BLE001
            warnings.warn(f"symm_mem import failed ({exc}); trying fallback", RuntimeWarning, stacklevel=2)
        if not _agree_all_ok(self.group, self.device, local_avail):
            return False
        assert symm_mem is not None
        buf: Tensor | None = None
        alloc_ok = False
        try:
            buf = symm_mem.empty(self.max_bytes, dtype=torch.uint8, device=self.device)
            alloc_ok = True
        except Exception as exc:  # noqa: BLE001
            warnings.warn(f"symm_mem alloc failed ({exc}); trying fallback", RuntimeWarning, stacklevel=2)
        if not _agree_all_ok(self.group, self.device, alloc_ok):
            return False
        assert buf is not None
        hdl: Any | None = None
        local_ok = False
        try:
            hdl = symm_mem.rendezvous(buf, group=self.group)
            local_ok = kind != "symm_multimem" or bool(getattr(hdl, "multicast_ptr", 0))
        except Exception as exc:  # noqa: BLE001
            warnings.warn(f"symm_mem init failed ({exc}); trying fallback", RuntimeWarning, stacklevel=2)
        if not _agree_all_ok(self.group, self.device, local_ok):
            return False
        self._buf = buf
        self._hdl = hdl
        self._has_multimem_ip = hasattr(torch.ops.symm_mem, "multimem_all_reduce_")
        self.backend = kind
        return True

    def _init_flashinfer(self, rank_group: Any) -> bool:
        FlashInferAllReduce = None
        ctx = None
        local_ready = False
        try:
            from flashinfer.comm import create_allreduce_fusion_workspace as _  # noqa: F401
            from flashinfer.comm.mnnvl import TorchDistBackend as _  # noqa: F401
            from resin.backend.cuda.parallel import FlashInferAllReduce as _FI, TensorParallelContext

            FlashInferAllReduce = _FI
            ctx = TensorParallelContext.from_group(rank_group)
            local_ready = bool(ctx.enabled)
        except Exception as exc:  # noqa: BLE001
            warnings.warn(f"FlashInferAllReduce import failed ({exc}); trying fallback", RuntimeWarning, stacklevel=2)
        if not _agree_all_ok(self.group, self.device, local_ready):
            return False
        assert FlashInferAllReduce is not None and ctx is not None

        budgets = [self.max_bytes]
        if self.max_bytes > _FALLBACK_MAX_BYTES:
            budgets.append(_FALLBACK_MAX_BYTES)
        last_exc: Exception | None = None
        for budget in budgets:
            fi = None
            ws_ok = False
            try:
                max_tokens = max(1, budget // (self.hidden_dim * self.dtype.itemsize))
                fi = FlashInferAllReduce(
                    ctx,
                    max_token_num=max_tokens,
                    hidden_dim=self.hidden_dim,
                    dtype=self.dtype,
                    enabled=True,
                )
                ws_ok = fi.workspace is not None
            except Exception as exc:  # noqa: BLE001
                last_exc = exc
            if not _agree_all_ok(self.group, self.device, ws_ok):
                continue
            assert fi is not None
            warmup_ok = False
            try:
                # Eagerly warm up FlashInfer's MNNVL JIT module before CUDA graph capture starts.
                fi.sum(torch.zeros((1, self.hidden_dim), dtype=self.dtype, device=self.device))
                torch.cuda.synchronize(self.device)
                warmup_ok = True
            except Exception as exc:  # noqa: BLE001
                last_exc = exc
            if _agree_all_ok(self.group, self.device, warmup_ok):
                self._flashinfer = fi
                self.backend = f"flashinfer:{fi.backend}"
                return True
        warnings.warn(f"FlashInferAllReduce init failed ({last_exc}); using fallback", RuntimeWarning, stacklevel=2)
        return False

    def _reduce_symm_chunk(self, chunk: Tensor) -> Tensor:
        assert self._buf is not None
        nbytes = chunk.numel() * chunk.element_size()
        view = self._buf[:nbytes].view(chunk.dtype).view(chunk.shape)
        view.copy_(chunk)
        if self.backend == "symm_oneshot":
            return torch.ops.symm_mem.one_shot_all_reduce(view, "sum", self.group_name)
        if self.backend == "symm_multimem":
            if getattr(self, "_has_multimem_ip", False) and nbytes >= _MULTIMEM_TWOSHOT_MIN_BYTES:
                torch.ops.symm_mem.multimem_all_reduce_(view, "sum", self.group_name)
                return view.clone()
            return torch.ops.symm_mem.multimem_one_shot_all_reduce(view, "sum", self.group_name)
        if self.backend == "symm_twoshot":
            torch.ops.symm_mem.two_shot_all_reduce_(view, "sum", self.group_name)
            return view.clone()
        raise RuntimeError(f"unexpected symm backend {self.backend!r}")

    def __call__(self, tensor: Tensor) -> Tensor:
        nbytes = tensor.numel() * tensor.element_size()
        if nbytes == 0:
            return tensor
        if self._buf is not None and tensor.is_contiguous():
            if nbytes <= self.max_bytes:
                return self._reduce_symm_chunk(tensor)
            # Slice oversized prefill tensors across the symmetric buffer instead of falling back to NCCL.
            elem_bytes = tensor.element_size()
            row_width = tensor.shape[-1] if tensor.ndim >= 2 else 1
            row_bytes = row_width * elem_bytes
            chunk_rows = self.max_bytes // row_bytes
            if row_bytes % 16 != 0:
                align_rows = 16 // math.gcd(16, row_bytes)
                chunk_rows = (chunk_rows // align_rows) * align_rows
            if chunk_rows > 0:
                flat = tensor.reshape(-1, row_width) if tensor.ndim >= 2 else tensor.reshape(-1, 1)
                out = torch.empty_like(flat)
                for start in range(0, flat.shape[0], chunk_rows):
                    end = min(start + chunk_rows, flat.shape[0])
                    out[start:end].copy_(self._reduce_symm_chunk(flat[start:end]))
                return out.view(tensor.shape)
        if self._flashinfer is not None:
            fi = self._flashinfer
            if (
                tensor.dtype == fi.dtype
                and tensor.shape[-1] == self.hidden_dim
                and tensor.is_contiguous()
            ):
                rows = tensor.numel() // self.hidden_dim
                if rows <= fi.max_token_num:
                    return fi.sum(tensor)
                flat = tensor.reshape(rows, self.hidden_dim)
                out = torch.empty_like(flat)
                step = fi.max_token_num
                for start in range(0, rows, step):
                    end = min(start + step, rows)
                    out[start:end].copy_(fi.sum(flat[start:end]))
                return out.view(tensor.shape)
            return fi.sum(tensor)
        dist.all_reduce(tensor, group=self.group)
        return tensor


def get_reducer(
    group: dist.ProcessGroup,
    *,
    device: torch.device,
    dtype: torch.dtype = torch.bfloat16,
    hidden_dim: int = 5120,
    rank_group: Any | None = None,
    backend: str | None = None,
) -> NvlinkAllReduce | None:
    chosen = mode() if backend is None else backend
    if chosen == "off":
        return None
    key = (id(group), torch.device(device), dtype, hidden_dim, chosen)
    if key not in _CACHE:
        _CACHE[key] = NvlinkAllReduce(
            group,
            device=device,
            dtype=dtype,
            hidden_dim=hidden_dim,
            backend=chosen,
            rank_group=rank_group,
        )
    return _CACHE[key]
