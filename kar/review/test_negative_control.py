"""Negative control for the engine op test test_k1_native_attention (engine/resin/models/cuda/tests/
test_deepseek_v41_hopper_gpu.py): run the unmodified op test with hopper._k1_kernel routed to the variant named by
ARC_REVIEW_K1_VARIANT. Expected: clean passes every mode; no_offset and dense_stride fail; int32_addr passes (the op
test's pools are a few MB, so it cannot see 2 GiB address wrap: test_k1_hazards.py's large-pool probe does)."""
import importlib.util
import os
import sys
from pathlib import Path

import pytest

from k1_variants import install

OPTEST_PATHS = (
    os.environ.get("ARC_REVIEW_OPTEST", ""),
    "/opt/arc/tests/models_cuda_tests/test_deepseek_v41_hopper_gpu.py",  # resin_app image (live mount)
    str(Path(__file__).resolve().parents[2] / "engine/resin/models/cuda/tests/test_deepseek_v41_hopper_gpu.py"),
)


def _optest():
    path = next(p for p in OPTEST_PATHS if p and os.path.exists(p))
    spec = importlib.util.spec_from_file_location("hopper_optest", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules["hopper_optest"] = module
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("mode", ["verify_fp4", "draft_fp8", "swa_only", "prefill_rows"])
def test_k1_native_attention_under_variant(mode, monkeypatch):
    install(monkeypatch)
    _optest().test_k1_native_attention(mode)
