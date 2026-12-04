"""RESIN_INKLING_CONV_ROWS: the short convolution with several consecutive rows per program gives the same bits as one
row per program (each row's arithmetic is unchanged), and its time on prompt-reading shapes."""
import json
import time

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")


def _inputs(rows, dynamic, width=2304, heads=8, dtype=torch.float32, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn(1, rows, width, generator=g, device="cuda").to(dtype)
    state = torch.randn(1, 3, width, generator=g, device="cuda").to(dtype)
    if dynamic:
        weight = torch.randn(4, width, generator=g, device="cuda") * 0.3
        coeff = (torch.randn(1, rows, heads, 4, generator=g, device="cuda") * 0.1).to(torch.bfloat16)
    else:
        weight, coeff = torch.randn(width, 4, generator=g, device="cuda") * 0.3, None
    return x, state, weight, coeff


@pytest.mark.parametrize("rows", [1024, 8192, 8191])
@pytest.mark.parametrize("dynamic", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_conv_rows_gives_the_same_bits(rows, dynamic, dtype, monkeypatch):
    from resin_models_cuda.inkling2 import triton as kernels
    x, state, weight, coeff = _inputs(rows, dynamic, dtype=dtype, seed=rows)
    monkeypatch.delenv(kernels.CONV_ROWS, raising=False)
    one, one_next = kernels.short_convolution(x, state, weight, coeff)
    monkeypatch.setenv(kernels.CONV_ROWS, "8")
    many, many_next = kernels.short_convolution(x, state, weight, coeff)
    assert torch.equal(one, many) and torch.equal(one_next, many_next)


def test_time_conv_rows(monkeypatch):
    from resin_models_cuda.inkling2 import triton as kernels
    out = {}
    for dynamic in (False, True):
        x, state, weight, coeff = _inputs(8192, dynamic)
        for rows in ("1", "4", "8", "16"):
            monkeypatch.setenv(kernels.CONV_ROWS, rows)
            kernels.short_convolution(x, state, weight, coeff)
            got = []
            for _ in range(3):
                torch.cuda.synchronize()
                t = time.perf_counter()
                for _ in range(20):
                    kernels.short_convolution(x, state, weight, coeff)
                torch.cuda.synchronize()
                got.append(round((time.perf_counter() - t) / 20 * 1e3, 4))
            out[f"{'dynamic' if dynamic else 'static'}_rows{rows}"] = got
    print("CONV_ROWS_TIME", json.dumps(out), flush=True)
