"""The CUDA stack's Python packages that model code imports at module level (triton, tilelang).

Tests that need them skip, with that reason, only where they cannot be imported (a CPU-only host such as the keyed CPU
test image); on a GPU host with the stack installed they run as before. Never a silent skip: the reason names the
missing package.
"""

from __future__ import annotations

import importlib.util

import pytest

MISSING = [name for name in ("triton", "tilelang") if importlib.util.find_spec(name) is None]
REASON = f"requires a CUDA GPU stack ({', '.join(MISSING)} not importable here)"

requires_cuda_stack = pytest.mark.skipif(bool(MISSING), reason=REASON)


def skip_module_without_cuda_stack() -> None:
    """For a test module whose own imports need the stack: call before those imports."""
    if MISSING:
        pytest.skip(REASON, allow_module_level=True)
