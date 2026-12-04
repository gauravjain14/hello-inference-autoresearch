"""Test-only stubs for optional CUDA packages unavailable on macOS."""

from __future__ import annotations

import importlib.util
import sys
from types import ModuleType

if importlib.util.find_spec("quack") is None:
    quack = ModuleType("quack")
    rotary = ModuleType("quack.rotary")

    def _unavailable(*args: object, **kwargs: object) -> object:
        del args, kwargs
        raise RuntimeError("Quack is unavailable in this test environment")

    setattr(quack, "rmsnorm", _unavailable)
    setattr(rotary, "apply_rotary", _unavailable)
    sys.modules["quack"] = quack
    sys.modules["quack.rotary"] = rotary

if importlib.util.find_spec("flashinfer") is None:
    flashinfer = ModuleType("flashinfer")
    comm = ModuleType("flashinfer.comm")
    mnnvl = ModuleType("flashinfer.comm.mnnvl")
    gemm = ModuleType("flashinfer.gemm")

    def _flashinfer_unavailable(*args: object, **kwargs: object) -> object:
        del args, kwargs
        raise RuntimeError("FlashInfer is unavailable in this test environment")

    setattr(gemm, "tinygemm_bf16", _flashinfer_unavailable)

    class _AllReduceFusionPattern:
        kAllReduce = 0
        kARResidualRMSNorm = 1

    class _AllReduceFusionWorkspace:
        backend = "unavailable"

    class _TorchDistBackend:
        def __init__(self, group: object = None) -> None:
            self.group = group

    setattr(comm, "AllReduceFusionPattern", _AllReduceFusionPattern)
    setattr(comm, "AllReduceFusionWorkspace", _AllReduceFusionWorkspace)
    setattr(comm, "allreduce_fusion", _flashinfer_unavailable)
    setattr(comm, "create_allreduce_fusion_workspace", _flashinfer_unavailable)
    setattr(mnnvl, "TorchDistBackend", _TorchDistBackend)
    sys.modules["flashinfer"] = flashinfer
    sys.modules["flashinfer.comm"] = comm
    sys.modules["flashinfer.comm.mnnvl"] = mnnvl
    sys.modules["flashinfer.gemm"] = gemm


import pytest  # noqa: E402


FRESH_BASETEMP = pytest.StashKey[object]()


@pytest.hookimpl(tryfirst=True)  # before pytest's own tmpdir setup reads --basetemp
def pytest_configure(config):
    """A run's temp folders are removed when its tests pass, and kept when one fails. Each run gets a fresh, unique
    --basetemp, so runs going on at the same time never share or prune each other's folders; pyproject.toml removes a
    passing test's tmp_path when it ends, and pytest_sessionfinish below removes the run's basetemp unless a test
    failed. A --basetemp you pass yourself is never removed here (pytest empties it at the start of a run)."""
    import getpass
    import os
    import tempfile
    import time
    import uuid
    from pathlib import Path

    # pytest's own pruning (numbered pytest-N folders, every garbage-* folder) and its `current` symlinks would reach
    # outside this run's folder, into folders of runs still going on: all stay off
    import _pytest.pathlib as _pl
    import _pytest.tmpdir as _td
    _pl._force_symlink = lambda *a, **k: None
    _pl.cleanup_dead_symlinks = lambda *a, **k: None
    _pl.cleanup_numbered_dir = lambda *a, **k: None
    _td.cleanup_dead_symlinks = lambda *a, **k: None
    if config.option.basetemp is not None:
        return
    try:
        user = getpass.getuser()
    except (KeyError, OSError):
        user = str(os.getuid())
    root = Path(os.environ.get("PYTEST_DEBUG_TEMPROOT") or tempfile.gettempdir()) / f"pytest-of-{user}"
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    base = root / f"run-{time.strftime('%Y%m%d-%H%M%S')}-{os.getpid()}-{uuid.uuid4().hex[:8]}"
    config.option.basetemp = str(base)
    config.stash[FRESH_BASETEMP] = base


@pytest.hookimpl(trylast=True)
def pytest_sessionfinish(session, exitstatus):
    """Remove this run's own basetemp when every test passed (or none ran); keep it when one failed or errored."""
    base = session.config.stash.get(FRESH_BASETEMP, None)
    if base is None or session.testsfailed or exitstatus not in (pytest.ExitCode.OK, pytest.ExitCode.NO_TESTS_COLLECTED):
        return
    from _pytest.pathlib import rm_rf  # makes read-only files writable first
    try:
        rm_rf(base)
    except OSError:  # best effort, as pytest's own removal of a passing test's tmp_path
        pass
