"""RESIN_INKLING_LOOP_MIX_ROWS: the loop message controllers over prompt-reading row counts in 3 kernels and 3 GEMMs per
stream give MessageController.forward's values (the per-controller path), and the time of both."""
import json
import time

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")


def _controller(width=2304, rank=64, seed=0):
    from resin_models_cuda.inkling2.model import MessageController
    g = torch.Generator(device="cuda").manual_seed(seed)
    c = MessageController(width, rank).cuda()
    for p, scale in ((c.down_weight, 0.02), (c.gain_weight, 0.05), (c.forget_weight, 0.05)):
        p.data = (torch.randn(p.shape, generator=g, device="cuda") * scale).to(torch.bfloat16)
    return c


@pytest.mark.parametrize("rows", [1, 37, 8192])
def test_rows_path_gives_the_controllers_values(rows):
    from resin_models_cuda.inkling2 import triton as kernels
    c = _controller()
    g = torch.Generator(device="cuda").manual_seed(rows)
    dest = torch.randn(1, rows, 2304, generator=g, device="cuda") * 3
    msg = torch.randn(1, rows, 2304, generator=g, device="cuda")
    want = c(dest, msg)
    got = kernels.mix_loop_message_rows(dest, msg, c.down_weight, c.gain_weight, c.forget_weight)
    diff = (got - want).abs().max().item()
    print("LOOP_MIX_EQUAL", json.dumps({"rows": rows, "bit_equal": bool(torch.equal(got, want)), "max_diff": diff}),
          flush=True)
    assert got.shape == want.shape and got.dtype == want.dtype
    assert diff <= 1e-6 * max(1.0, want.abs().max().item())


def test_time_rows_path():
    from resin_models_cuda.inkling2 import triton as kernels
    c = _controller()
    dest = torch.randn(1, 8192, 2304, device="cuda")
    msg = torch.randn(1, 8192, 2304, device="cuda")
    calls = {"controller": lambda: c(dest, msg),
             "rows_path": lambda: kernels.mix_loop_message_rows(dest, msg, c.down_weight, c.gain_weight, c.forget_weight)}
    row = {}
    for name, call in calls.items():
        call()
        got = []
        for _ in range(3):
            torch.cuda.synchronize()
            t = time.perf_counter()
            for _ in range(10):
                call()
            torch.cuda.synchronize()
            got.append(round((time.perf_counter() - t) / 10 * 1e3, 3))
        row[name] = got
    print("LOOP_MIX_TIME", json.dumps(row), flush=True)
