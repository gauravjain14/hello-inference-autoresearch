"""pytest plugin for the negative control of engine/resin/models/cuda/tests/test_deepseek_v41_k1_native_gpu.py.

Load with ``-p k1_native_plants`` (kar/review on sys.path); ARC_REVIEW_K1_VARIANT plants one bug for every test:

  clean              nothing planted
  int32_addr         the reviewer's planted kernel (plant_int32_addr.py, via k1_variants): int32 row address
  window_off_by_one  prefill_native_rows translates window index i through history row i + 1
  no_empty_guard     _native_rows without its empty-table guard (the translation before adbceaa)

The kernel plant replaces k1_sparse_mla.kernel_fn, which hopper._k1_kernel imports once its cache is cleared, so the
test's own ARC_HOPPER_ATTN=native selection resolves to the planted kernel. Each prefill plant is the committed
function's source with exactly one textual change (as make_plants.py does for the kernel), compiled at test time, so
it cannot drift from the committed code by more than its bug.
"""
import functools
import inspect
import os

import pytest

VARIANT = os.environ.get("ARC_REVIEW_K1_VARIANT", "clean")
KERNEL_PLANTS = ("int32_addr", "no_offset", "dense_stride")
SOURCE_PLANTS = {
    "window_off_by_one": (
        "prefill_native_rows",
        '        layout["window_native"] = _native_rows(rows, indices)\n',
        '        layout["window_native"] = _native_rows(rows.reshape(-1)[1:], indices)  # PLANTED: off by one\n',
    ),
    "no_empty_guard": (
        "_native_rows",
        "    if not table.numel():\n        return torch.full_like(indices, -1, dtype=torch.int32)\n",
        "",
    ),
}


@functools.cache
def _planted_kernel():
    from k1_variants import kernel_module

    return kernel_module().kernel_fn


def _planted_source(module, name, old, new):
    source = inspect.getsource(getattr(module, name))
    if source.count(old) != 1:
        raise RuntimeError(f"plant {VARIANT}: expected exactly one match in {module.__name__}.{name}")
    namespace = dict(vars(module))
    exec(compile(source.replace(old, new), f"<plant {VARIANT}: {module.__name__}.{name}>", "exec"), namespace)
    return namespace[name]


@pytest.fixture(autouse=True)
def _k1_review_plant(monkeypatch):
    from resin_models_cuda.deepseek_v41 import attention, hopper

    if VARIANT in KERNEL_PLANTS:
        from resin_models_cuda.deepseek_v41.sm90 import k1_sparse_mla

        monkeypatch.setattr(k1_sparse_mla, "kernel_fn", _planted_kernel())
    elif VARIANT in SOURCE_PLANTS:
        name, old, new = SOURCE_PLANTS[VARIANT]
        monkeypatch.setattr(attention, name, _planted_source(attention, name, old, new))
    elif VARIANT != "clean":
        raise RuntimeError(f"unknown ARC_REVIEW_K1_VARIANT {VARIANT!r}")
    hopper._k1_kernel.cache_clear()
    yield
    hopper._k1_kernel.cache_clear()
