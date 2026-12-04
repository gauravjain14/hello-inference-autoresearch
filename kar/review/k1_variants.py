"""Which K1 kernel the review tests exercise: ARC_REVIEW_K1_VARIANT = clean (the committed engine module, default) or
one of the planted copies written by make_plants.py (no_offset, dense_stride, int32_addr)."""
import importlib
import importlib.util
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
VARIANT = os.environ.get("ARC_REVIEW_K1_VARIANT", "clean")
COMMITTED = "resin_models_cuda.deepseek_v41.sm90.k1_sparse_mla"
WORKTREE_KERNEL = HERE.parents[1] / "engine/resin/models/cuda/resin_models_cuda/deepseek_v41/sm90/k1_sparse_mla.py"


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def kernel_module():
    """The module under test. Clean: the engine's own import (the image mounts the worktree's model package), or the
    worktree file when resin_models_cuda is not importable (local runs)."""
    if VARIANT != "clean":
        return _load(f"k1_plant_{VARIANT}", HERE / f"plant_{VARIANT}.py")
    try:
        return importlib.import_module(COMMITTED)
    except ImportError:
        return _load("k1_sparse_mla_worktree", WORKTREE_KERNEL)


def install(monkeypatch):
    """Route hopper._k1_kernel (the engine dispatch) to the selected variant. Clean leaves the dispatch untouched and
    checks that it really resolves to the committed module, so a skipped or stand-in run cannot pass as clean."""
    from resin_models_cuda.deepseek_v41 import hopper

    if VARIANT == "clean":
        fn = hopper._k1_kernel()
        assert fn is not None and fn.__module__ == COMMITTED, fn
        return fn
    fn = kernel_module().kernel_fn
    monkeypatch.setattr(hopper, "_k1_kernel", lambda: fn)
    return fn
