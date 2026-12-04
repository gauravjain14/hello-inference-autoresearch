"""Host-resident Engram tables: one shared copy per node, read by every rank's GPU through UVA.

The two V4.1 Engram tables are 202.8 GB (FP8 rows + UE8M0 scales). Row-sharding them over four H200s would take
~50 GB of HBM per GPU, so on Hopper they live in host memory instead:

* One loader process (rank 0) creates an anonymous shared-memory file per tensor (``memfd_create``), streams the
  checkpoint bytes straight into it with parallel ``readinto`` calls, and publishes ``(pid, fd, nbytes)`` in a
  handle file. Other ranks reopen the same memory through ``/proc/<pid>/fd/<fd>``, so the node holds one copy.
* Every rank ``mmap``s the region, registers it with ``cudaHostRegister`` (portable + mapped) and wraps the device
  pointer as a CUDA tensor through ``__cuda_array_interface__``. The existing Triton row-gather kernel then reads
  host memory directly with ordinary loads, inside or outside CUDA graphs. No NCCL owner lookup is involved.

This is the vLLM/SGLang approach (UVA zero-copy gathers from pinned shared host memory), without sorting/dedup or
huge pages: those are performance work (K6).
"""

from __future__ import annotations

import ctypes
import json
import mmap
import os
import struct
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch

_HANDLE_DIR = Path(os.environ.get("RESIN_ENGRAM_HOST_DIR", "/tmp/resin-engram-host"))
_CHUNK = 256 << 20
_KEEP: list[object] = []  # mappings, fds and registrations live for the process


class _CudaArray:
    def __init__(self, pointer: int, shape: tuple[int, ...]):
        self.__cuda_array_interface__ = {
            "shape": shape,
            "typestr": "|u1",
            "data": (pointer, False),
            "version": 3,
            "strides": None,
        }


def _cudart():
    from cuda.bindings import runtime

    return runtime


def _check(result):
    error = result[0] if isinstance(result, tuple) else result
    if int(error) != 0:
        raise RuntimeError(f"CUDA runtime call failed: {error}")
    return result[1] if isinstance(result, tuple) and len(result) > 1 else None


def _memfd(name: str) -> int:
    """os.memfd_create, or glibc's memfd_create through ctypes when this Python build lacks the wrapper."""
    if hasattr(os, "memfd_create"):
        return os.memfd_create(name, 0)
    libc = ctypes.CDLL(None, use_errno=True)
    fd = libc.memfd_create(name.encode(), 0)
    if fd < 0:
        error = ctypes.get_errno()
        raise OSError(error, f"memfd_create failed: {os.strerror(error)}")
    return fd


def _safetensor_span(path: Path, name: str) -> tuple[int, int, list[int], str]:
    with open(path, "rb") as handle:
        length = struct.unpack("<Q", handle.read(8))[0]
        header = json.loads(handle.read(length))
    info = header[name]
    start, end = info["data_offsets"]
    return 8 + length + start, end - start, info["shape"], info["dtype"]


def _fill(view: memoryview, path: Path, offset: int, nbytes: int, threads: int) -> None:
    def work(index: int) -> int:
        lo = index * _CHUNK
        hi = min(nbytes, lo + _CHUNK)
        with open(path, "rb", buffering=0) as handle:
            handle.seek(offset + lo)
            done = 0
            while done < hi - lo:
                count = handle.readinto(view[lo + done : hi])
                if not count:
                    raise OSError(f"short read from {path} at {offset + lo + done}")
                done += count
        return hi - lo

    with ThreadPoolExecutor(threads) as pool:
        total = sum(pool.map(work, range((nbytes + _CHUNK - 1) // _CHUNK)))
    if total != nbytes:
        raise OSError(f"read {total} of {nbytes} bytes from {path}")


def _handles_path() -> Path:
    # Every rank of one serving group shares the spawning parent process.
    return _HANDLE_DIR / f"{os.getppid()}.json"


def _publish(name: str, record: dict) -> None:
    _HANDLE_DIR.mkdir(parents=True, exist_ok=True)
    path = _handles_path()
    current = json.loads(path.read_text()) if path.exists() else {}
    current[name] = record
    temporary = path.with_suffix(f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(current))
    temporary.replace(path)


def _wait_for(name: str, timeout: float) -> dict:
    path, deadline = _handles_path(), time.monotonic() + timeout
    while time.monotonic() < deadline:
        if path.exists():
            try:
                records = json.loads(path.read_text())
            except json.JSONDecodeError:
                records = {}
            if name in records:
                return records[name]
        time.sleep(1.0)
    raise TimeoutError(f"host Engram table {name} was not published within {timeout:.0f}s")


def shared_host_tensor(
    name: str,
    source: Path,
    *,
    loader: bool,
    device: torch.device,
    threads: int = 16,
    timeout: float = 3600.0,
) -> tuple[torch.Tensor, dict]:
    """Return a CUDA uint8 view [rows, row_bytes] of one checkpoint tensor kept in shared host memory."""
    offset, nbytes, shape, dtype = _safetensor_span(source, name)
    if len(shape) != 2 or dtype not in ("F8_E4M3", "F8_E8M0"):
        raise ValueError(f"unexpected Engram tensor {name}: {dtype} {shape}")
    stats = {"name": name, "bytes": nbytes, "loader": loader}
    started = time.monotonic()
    if loader:
        fd = _memfd(f"engram-{name}")
        os.ftruncate(fd, nbytes)
        mapping = mmap.mmap(fd, nbytes, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE)
        _fill(memoryview(mapping), source, offset, nbytes, threads)
        _publish(name, {"pid": os.getpid(), "fd": fd, "bytes": nbytes})
        stats["read_s"] = round(time.monotonic() - started, 1)
    else:
        record = _wait_for(name, timeout)
        if record["bytes"] != nbytes:
            raise ValueError(f"published Engram table {name} has the wrong size")
        fd = os.open(f"/proc/{record['pid']}/fd/{record['fd']}", os.O_RDWR)
        mapping = mmap.mmap(fd, nbytes, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE)
        stats["wait_s"] = round(time.monotonic() - started, 1)
    pointer = ctypes.addressof(ctypes.c_char.from_buffer(mapping))
    runtime = _cudart()
    registered = time.monotonic()
    with torch.cuda.device(device):
        flags = runtime.cudaHostRegisterPortable | runtime.cudaHostRegisterMapped
        _check(runtime.cudaHostRegister(pointer, nbytes, flags))
        device_pointer = int(_check(runtime.cudaHostGetDevicePointer(pointer, 0)))
        tensor = torch.as_tensor(_CudaArray(device_pointer, (shape[0], nbytes // shape[0])), device=device)
    stats["register_s"] = round(time.monotonic() - registered, 1)
    if tensor.data_ptr() != device_pointer or tensor.device != device:
        raise RuntimeError("UVA tensor does not alias the registered host mapping")
    _KEEP.extend((mapping, fd))
    return tensor, stats


def load_host_engram(model_path: Path, model, *, loader: bool, device: torch.device) -> list[dict]:
    """Attach every host-placed Engram table of `model` (ParallelEngramEmbedding with host=True)."""
    from resin.backend.safetensors import indexed_tensor_files

    files = indexed_tensor_files(Path(model_path), require_index=True)
    report = []
    for layer in model.layers:
        engram = getattr(layer, "engram", None)
        if engram is None or not engram.embed.host:
            continue
        prefix = f"layers.{layer.layer_id}.engram.embed"
        weight, stats_w = shared_host_tensor(f"{prefix}.weight", files[f"{prefix}.weight"], loader=loader,
                                             device=device)
        scale, stats_s = shared_host_tensor(f"{prefix}.scale", files[f"{prefix}.scale"], loader=loader,
                                            device=device)
        engram.embed.attach_host(weight.view(torch.float8_e4m3fn), scale.view(torch.float8_e8m0fnu))
        report += [stats_w, stats_s]
    return report
