"""Low-latency NVLink all-reduce for 4xH200 DeepSeek-V4.1 decode/verify steps.

Selected with RESIN_M_NVLINK_ALLREDUCE:
  off / 0 (default): ordinary torch.distributed.all_reduce (NCCL)
  auto / 1:          PyTorch symmetric-memory one_shot_all_reduce (NVLink P2P, deterministic rank order),
                     falling back to FlashInferAllReduce then NCCL
  symm_oneshot:      torch.ops.symm_mem.one_shot_all_reduce (NVLink P2P, fixed rank order 0..W-1)
  symm_twoshot:      torch.ops.symm_mem.two_shot_all_reduce_ (NVLink P2P, cloned out)
  symm_multimem:     torch.ops.symm_mem.multimem_one_shot_all_reduce (NVSwitch multicast)
  flashinfer:        resin.backend.cuda.parallel.FlashInferAllReduce (TRT-LLM NVLink P2P)

All layers sharing one process group reuse a single pre-allocated symmetric workspace (16 MB by default),
initialized eagerly at weight preparation so CUDA graph capture only records device kernels.
"""

from __future__ import annotations

import os
import warnings
from typing import Any

import torch
import torch.distributed as dist
from torch import Tensor

# 48 MB default: covers up to 4,915 BF16 rows of width 5120 (including 4,096-token prefill chunks)
DEFAULT_MAX_BYTES = int(os.environ.get("RESIN_M_NVLINK_AR_MAX_BYTES", str(48 * 1024 * 1024)))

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
        self.max_bytes = max_bytes
        self.backend = "nccl"
        self._buf: Tensor | None = None
        self._hdl: Any | None = None
        self._flashinfer: Any | None = None

        if backend == "auto":
            # Measured on 4xH200: flashinfer:mnnvl is fastest for BF16 (14.1-19.5 us vs 40-48 us NCCL, 100% graph-eq);
            # symm_twoshot is fastest for FP32 (18.7-39.9 us vs 42-62 us NCCL, 0.0 max diff vs NCCL).
            if self.dtype == torch.bfloat16 and rank_group is not None and self._init_flashinfer(rank_group):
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
        try:
            import torch.distributed._symmetric_memory as symm_mem

            if not hasattr(torch.ops, "symm_mem"):
                return False
            op_name = {
                "symm_oneshot": "one_shot_all_reduce",
                "symm_twoshot": "two_shot_all_reduce_",
                "symm_multimem": "multimem_one_shot_all_reduce",
            }[kind]
            if not hasattr(torch.ops.symm_mem, op_name):
                return False
            buf = symm_mem.empty(self.max_bytes, dtype=torch.uint8, device=self.device)
            hdl = symm_mem.rendezvous(buf, group=self.group)
            if kind == "symm_multimem" and not getattr(hdl, "multicast_ptr", 0):
                return False
            self._buf = buf
            self._hdl = hdl
            self.backend = kind
            return True
        except Exception as exc:  # noqa: BLE001
            warnings.warn(f"symm_mem init failed ({exc}); trying fallback", RuntimeWarning, stacklevel=2)
            return False

    def _init_flashinfer(self, rank_group: Any) -> bool:
        try:
            from resin.backend.cuda.parallel import FlashInferAllReduce, TensorParallelContext

            max_tokens = max(1, self.max_bytes // (self.hidden_dim * self.dtype.itemsize))
            ctx = TensorParallelContext.from_group(rank_group)
            fi = FlashInferAllReduce(
                ctx,
                max_token_num=max_tokens,
                hidden_dim=self.hidden_dim,
                dtype=self.dtype,
                enabled=True,
            )
            if fi.workspace is None:
                return False
            # Eagerly warm up FlashInfer's MNNVL JIT module before CUDA graph capture starts.
            fi.sum(torch.zeros((1, self.hidden_dim), dtype=self.dtype, device=self.device))
            torch.cuda.synchronize(self.device)
            self._flashinfer = fi
            self.backend = f"flashinfer:{fi.backend}"
            return True
        except Exception as exc:  # noqa: BLE001
            warnings.warn(f"FlashInferAllReduce init failed ({exc}); using NCCL", RuntimeWarning, stacklevel=2)
            return False

    def __call__(self, tensor: Tensor) -> Tensor:
        nbytes = tensor.numel() * tensor.element_size()
        if nbytes == 0:
            return tensor
        if self._buf is not None and nbytes <= self.max_bytes and tensor.is_contiguous():
            # Symmetric memory alignment: 16-byte aligned slice
            view = self._buf[:nbytes].view(tensor.dtype).view(tensor.shape)
            view.copy_(tensor)
            if self.backend == "symm_oneshot":
                return torch.ops.symm_mem.one_shot_all_reduce(view, "sum", self.group_name)
            if self.backend == "symm_multimem":
                return torch.ops.symm_mem.multimem_one_shot_all_reduce(view, "sum", self.group_name)
            if self.backend == "symm_twoshot":
                torch.ops.symm_mem.two_shot_all_reduce_(view, "sum", self.group_name)
                return view.clone()
        if self._flashinfer is not None:
            return self._flashinfer.sum(tensor)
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
