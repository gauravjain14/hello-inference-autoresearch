"""The HC down projection kernel (``hyper.down_projection``) in Triton's interpreter (CPU).

The kernel splits K over programs, each writing an FP32 partial; the last program of each output block (a device
counter it resets) sums the partials in split order and stores BF16. This runs the kernel itself on a CPU-only host
against ``F.linear`` in FP32 on BF16 inputs, at row counts with one and two row blocks and an output count whose last
block is partly masked (as the model's 256 + 4), twice on one set of counters: the second call only sees a correct
result if the first left every counter zero. Negative control: plants/qwen4_hyper_down_counter_reset.patch.

The prompt path's ``_gate_mean_kernel`` (sigmoid of the up projection times the normed streams, mean over the
streams) runs here too, with two column blocks per row so a wrong stream or block offset reads another feature.
Negative control: plants/qwen4_hyper_gate_mean_stream_stride.patch.
"""

import importlib.util
import os
import sys
from pathlib import Path

import pytest
import torch

CUDA = torch.cuda.is_available()
if not CUDA and "triton" not in sys.modules:
    os.environ.setdefault("TRITON_INTERPRET", "1")
pytest.importorskip("triton.language")
INTERPRET = os.environ.get("TRITON_INTERPRET") == "1"
pytestmark = pytest.mark.skipif(
    CUDA or not INTERPRET, reason="CPU-only host where this module imports Triton first (GPU: test_qwen4_hyper.py)"
)


def _load_hyper():
    path = Path(__file__).resolve().parents[1] / "resin_models_cuda" / "qwen4" / "hyper.py"
    spec = importlib.util.spec_from_file_location("qwen4_hyper_interp", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_down_projection_runs_and_is_finite():
    hyper = _load_hyper()
    width, outputs = 32 * hyper._DOWN_SPLIT, hyper._DOWN_N + 4
    normed = torch.ones(2, width)
    projection = torch.full((outputs, width), 1.0 / width)
    got = hyper.down_projection(normed, projection, hyper.counters_for("cpu"), interpreted=True)
    assert got.shape == (2, outputs)
    assert bool(torch.isfinite(got).all())


@pytest.mark.parametrize("rows", [1, 5])
def test_gate_mean_kernel_matches_torch(rows):
    hyper = _load_hyper()
    streams, hidden, columns = 4, 64, 32  # two column blocks per row
    generator = torch.Generator().manual_seed(rows)
    # FP32 holding BF16 values: the interpreter does not read BF16 tensors correctly (test_qwen4_qsa_decode.py).
    up = (torch.randn(rows, streams * hidden, generator=generator) * 2).bfloat16().float()
    normed = torch.randn(rows, streams * hidden, generator=generator).bfloat16().float()
    mixed = torch.full((rows, hidden), float("nan"))
    hyper._gate_mean_kernel[(rows, hidden // columns)](
        up, normed, mixed, HIDDEN=hidden, STREAMS=streams, BLOCK_COLUMNS=columns, USE_PDL=False
    )
    # mix_up_reference's last steps on BF16 tensors: sigmoid, product with the normed streams, mean over streams.
    gate = torch.sigmoid(up.bfloat16())
    shape = (streams, hidden)
    want = (gate.unflatten(-1, shape) * normed.bfloat16().unflatten(-1, shape)).mean(-2).float()
    assert bool(torch.isfinite(mixed).all()), "a column block was not written"
    # The interpreter's FP32 -> BF16 casts truncate where the GPU rounds (a few BF16 ulps of O(1) values).
    torch.testing.assert_close(mixed, want, atol=0.03, rtol=0.03)


@pytest.mark.parametrize("rows", [1, 3, 17])
def test_down_projection_matches_linear_twice_on_one_counter_set(rows):
    hyper = _load_hyper()
    width, outputs = 32 * hyper._DOWN_SPLIT, hyper._DOWN_N + 4
    generator = torch.Generator().manual_seed(rows)
    counters = hyper.counters_for("cpu")
    for call in range(2):
        # FP32 holding BF16 values: the interpreter does not read BF16 tensors correctly (test_qwen4_qsa_decode.py).
        normed = torch.randn(rows, width, generator=generator).bfloat16().float()
        projection = (torch.randn(outputs, width, generator=generator) * width**-0.5).bfloat16().float()
        got = hyper.down_projection(normed, projection, counters, interpreted=True)
        want = torch.nn.functional.linear(normed, projection)
        assert got.shape == (rows, outputs) and got.dtype == torch.float32
        assert bool(torch.isfinite(got.float()).all()), f"call {call}: non-finite output"
        # BF16 rounding of the FP32 sum: half an ulp (2^-8 relative) plus FP32 reduction-order noise.
        tolerance = want.abs() * 2.0**-7 + 1e-3
        assert bool(((got.float() - want).abs() <= tolerance).all()), f"call {call}"
        assert int(counters.abs().sum()) == 0, f"call {call} left counters {counters.nonzero().flatten().tolist()}"
