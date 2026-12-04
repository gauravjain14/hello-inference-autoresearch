"""CPU check of the batch-invariant router kernels (resin_models_cuda/deepseek_v41/router.py) in Triton's
interpreter, against an FP64 implementation of the checkpoint's routing.

The interpreter evaluates the kernels' FP32 math with numpy, so these tests check the kernels' structure (chunk
indexing, row blocks, image bias, biased top-k, normalization, scaling) to FP32 tolerance. Bit-level invariance and
timing are measured on the GPU (test_deepseek_v41_router_gpu.py). Interpreter mode must be on before Triton is
imported, so each check runs in a fresh Python process.
"""

import os
import subprocess
import sys
import types
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

tl = pytest.importorskip("triton.language")
DIM = 1024
CHECKS = (
    "check_matches_fp64",
    "check_image_tokens_select_with_image_bias",
    "check_row_blocks_and_padding_do_not_change_a_row",
    "check_empty_and_invalid_shapes",
    "check_nan_and_inf_rows_pick_distinct_valid_experts",
    "check_dot_kernel_matches_fp64_and_its_row_blocks",
)


@pytest.mark.parametrize("check", CHECKS)
def test_router_in_triton_interpreter(check):
    script = (
        "import importlib.util\n"
        f"spec = importlib.util.spec_from_file_location('router_checks', {str(Path(__file__))!r})\n"
        "checks = importlib.util.module_from_spec(spec)\n"
        "spec.loader.exec_module(checks)\n"
        f"checks.{check}(checks.load_router())\n"
    )
    env = {
        **os.environ,
        "TRITON_INTERPRET": "1",
        "PYTHONPATH": os.pathsep.join(sys.path),
    }
    proc = subprocess.run(
        [sys.executable, "-c", script],
        env=env,
        capture_output=True,
        text=True,
        timeout=900,
    )
    assert proc.returncode == 0, proc.stdout[-4000:] + proc.stderr[-6000:]


def _exp(x):
    return tl.exp(x)


def _log1p(x):
    return tl.log(1.0 + x)


def load_router():
    """router.py with interpreted kernels. Older interpreters lack libdevice, so exp/log1p use tl.exp/tl.log."""
    assert os.environ.get("TRITON_INTERPRET") == "1"
    import triton

    from resin_models_cuda.deepseek_v41 import router

    router.libdevice = types.SimpleNamespace(
        exp=triton.jit(_exp), log1p=triton.jit(_log1p)
    )
    return router


def reference(
    hidden, weight, bias, *, topk, temperature, route_scale, normalize, row_bias=None
):
    """FP64 routing: sqrt(softplus(x W^T / T)), top-k of scores + bias, normalized selected scores x scale."""
    scores = F.softplus(hidden.double() @ weight.double().T / temperature).sqrt()
    biased = scores + (bias.double() if row_bias is None else row_bias.double())
    top = biased.topk(topk + 1, dim=-1)
    indices = top.indices[:, :topk]
    weights = scores.gather(-1, indices)
    if normalize:
        weights = weights / (weights.sum(-1, keepdim=True) + 1e-20)
    margin = top.values[:, topk - 1] - top.values[:, topk]
    return weights * route_scale, indices, biased, margin


def inputs(rows, experts, seed=0):
    g = torch.Generator().manual_seed(seed)
    hidden = torch.randn(rows, DIM, generator=g).bfloat16()
    weight = (torch.randn(experts, DIM, generator=g) * DIM**-0.5).bfloat16()
    bias = torch.randn(experts, generator=g) * 0.05
    return hidden, weight, bias


def check_matches_fp64(router):
    cases = [
        (384, 6, 5, 1.0, True),
        (128, 3, 37, 1.0, True),
        (384, 6, 9, 0.7, True),
        (64, 1, 3, 1.0, False),
        (100, 4, 6, 1.0, True),
    ]
    for experts, topk, rows, temperature, normalize in cases:
        hidden, weight, bias = inputs(rows, experts, seed=rows)
        selection = torch.empty(rows, experts)
        weights, indices = router.route(
            hidden,
            weight,
            bias,
            topk=topk,
            temperature=temperature,
            route_scale=1.5,
            normalize=normalize,
            selection_out=selection,
            block_rows=4,
        )
        w64, i64, biased64, margin = reference(
            hidden,
            weight,
            bias,
            topk=topk,
            temperature=temperature,
            route_scale=1.5,
            normalize=normalize,
        )
        clear = margin > 1e-5  # rows without a near tie at the k-th boundary
        assert weights.dtype == torch.float32 and indices.dtype == torch.int32
        assert weights.shape == indices.shape == (rows, topk)
        assert torch.equal(indices.long()[clear], i64[clear])
        assert (weights.double() - w64)[clear].abs().max() < 1e-6
        assert (selection.double() - biased64).abs().max() < 1e-6


def check_image_tokens_select_with_image_bias(router):
    rows, experts, topk, image_token = 12, 128, 3, 7
    hidden, weight, bias = inputs(rows, experts, seed=3)
    image_bias = torch.zeros(experts)
    image_bias[100:103] = 10.0  # image rows must pick experts 100-102
    ids = torch.tensor([7, 1, 7, 2, 3, 7, 0, 7, 9, 7, 7, 4])
    kwargs = dict(
        topk=topk,
        temperature=1.0,
        route_scale=1.0,
        normalize=True,
        image_bias=image_bias,
        image_token_id=image_token,
    )
    weights, indices = router.route(hidden, weight, bias, input_ids=ids, **kwargs)
    image = ids == image_token
    assert torch.equal(
        indices[image].sort(-1).values,
        torch.tensor([[100, 101, 102]] * int(image.sum())).int(),
    )
    row_bias = torch.where(image[:, None], image_bias, bias)
    w64, i64, _, _ = reference(
        hidden,
        weight,
        bias,
        topk=topk,
        temperature=1.0,
        route_scale=1.0,
        normalize=True,
        row_bias=row_bias,
    )
    assert torch.equal(indices.long(), i64)
    assert (weights.double() - w64).abs().max() < 1e-6
    # Without ids (decode rows) every row selects with the text bias.
    _, text = router.route(hidden, weight, bias, **kwargs)
    assert not torch.equal(text[image], indices[image])
    assert torch.equal(text[~image], indices[~image])


def check_row_blocks_and_padding_do_not_change_a_row(router):
    """A row's outputs alone, inside more rows, zero-padded, and under any rows-per-program value."""
    hidden, weight, bias = inputs(21, 128, seed=5)
    kwargs = dict(topk=3, temperature=1.0, route_scale=1.5, normalize=True)
    probes = (0, 7, 20)
    alone = [router.route(hidden[i : i + 1], weight, bias, **kwargs) for i in probes]
    padded = torch.cat([hidden, torch.zeros(11, DIM, dtype=hidden.dtype)])
    for block_rows in (1, 3, 16, 64):
        for batch in (hidden, padded):
            weights, indices = router.route(
                batch, weight, bias, block_rows=block_rows, **kwargs
            )
            for (w, i), row in zip(alone, probes):
                assert torch.equal(weights[row : row + 1], w) and torch.equal(
                    indices[row : row + 1], i
                )


def check_empty_and_invalid_shapes(router):
    hidden, weight, bias = inputs(4, 64)
    kwargs = dict(temperature=1.0, route_scale=1.0, normalize=True)
    weights, indices = router.route(hidden[:0], weight, bias, topk=2, **kwargs)
    assert weights.shape == (0, 2) and indices.shape == (0, 2)
    for bad in (
        lambda: router.route(
            hidden[:, :1000], weight[:, :1000], bias, topk=2, **kwargs
        ),  # dim % 512
        lambda: router.route(hidden, weight, bias, topk=65, **kwargs),
        lambda: router.route(
            hidden,
            weight,
            bias,
            topk=2,
            input_ids=torch.zeros(3, dtype=torch.long),
            image_bias=bias,
            **kwargs,
        ),
        lambda: router.route(
            hidden, weight, bias, topk=2, selection_out=torch.empty(4, 63), **kwargs
        ),
    ):
        try:
            bad()
        except ValueError:
            continue
        raise AssertionError("router accepted an invalid shape")


def check_nan_and_inf_rows_pick_distinct_valid_experts(router):
    """A NaN or infinite hidden row still selects distinct experts below the expert count (out-of-range ids would
    index past the expert-parallel owners); finite rows of the same call are unaffected."""
    for experts, topk in ((384, 6), (128, 3), (100, 4)):
        hidden, weight, bias = inputs(4, experts, seed=experts)
        clean = router.route(
            hidden,
            weight,
            bias,
            topk=topk,
            temperature=1.0,
            route_scale=1.5,
            normalize=True,
        )
        hidden[1] = float("nan")
        hidden[2, 0] = float("inf")
        weights, indices = router.route(
            hidden,
            weight,
            bias,
            topk=topk,
            temperature=1.0,
            route_scale=1.5,
            normalize=True,
        )
        assert int(indices.min()) >= 0 and int(indices.max()) < experts
        assert all(len(set(row.tolist())) == topk for row in indices)
        for row in (0, 3):
            assert torch.equal(indices[row], clean[1][row])
            assert torch.equal(weights[row], clean[0][row])


def check_dot_kernel_matches_fp64_and_its_row_blocks(router):
    """RESIN_M_ROUTER_DOT's kernel: routing within FP32 tolerance of FP64, and a row's chunk sums the same whether it
    is routed alone, at another position, or among rows that take the larger block sizes (rows > 32)."""
    for experts, topk, rows in ((384, 6, 5), (128, 3, 37), (384, 6, 40)):
        hidden, weight, bias = inputs(rows, experts, seed=50 + rows)
        selection = torch.empty(rows, experts)
        weights, indices = router.route(
            hidden, weight, bias, topk=topk, temperature=1.0, route_scale=1.5, normalize=True,
            selection_out=selection, dot=True,
        )
        w64, i64, biased64, margin = reference(
            hidden, weight, bias, topk=topk, temperature=1.0, route_scale=1.5, normalize=True
        )
        clear = margin > 1e-5
        assert torch.equal(indices.long()[clear], i64[clear])
        assert (weights.double() - w64)[clear].abs().max() < 1e-6
        assert (selection.double() - biased64).abs().max() < 1e-6
        alone = router.route(
            hidden[rows - 1 :], weight, bias, topk=topk, temperature=1.0, route_scale=1.5, normalize=True, dot=True
        )
        assert torch.equal(alone[0][0], weights[rows - 1]) and torch.equal(alone[1][0], indices[rows - 1])
