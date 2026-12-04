"""RESIN_INKLING_ATTN_RES_ROW_MAJOR: a residual mix with several queries launched row-major (a row's queries one after
the other) gives the same bits as the (rows, queries) grid, and its time on prompt-reading shapes."""
import json
import time

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")


def _case(n_sources, queries, rows=8192, width=2304, addend=False, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    sources = [torch.randn(1, rows, width, generator=g, device="cuda") * (1 + i) for i in range(n_sources)]
    query = torch.randn(queries, width, generator=g, device="cuda") * 0.05
    add = torch.randn(1, rows, width, generator=g, device="cuda") if addend else None
    return sources, query, add


@pytest.mark.parametrize("n_sources", [2, 5, 8])
@pytest.mark.parametrize("queries", [1, 3, 4])
@pytest.mark.parametrize("addend", [False, True])
@pytest.mark.parametrize("normalize", [False, True])
def test_row_major_gives_the_same_bits(n_sources, queries, addend, normalize, monkeypatch):
    from resin_models_cuda.inkling2 import triton as kernels
    sources, query, add = _case(n_sources, queries, rows=1031, addend=addend, seed=n_sources * 10 + queries)
    monkeypatch.delenv(kernels.ATTN_RES_ROW_MAJOR, raising=False)
    one = kernels.block_attention_residual(sources, query, normalize, add)
    monkeypatch.setenv(kernels.ATTN_RES_ROW_MAJOR, "1")
    two = kernels.block_attention_residual(sources, query, normalize, add)
    assert all(torch.equal(a, b) for a, b in zip(one, two, strict=True))


@pytest.mark.parametrize("queries", [1, 3])
def test_normed_row_major_gives_the_same_bits(queries, monkeypatch):
    from resin_models_cuda.inkling2 import triton as kernels
    sources, query, _ = _case(6, queries, rows=999, seed=queries)
    norms = tuple(torch.randn(2304, device="cuda").to(torch.bfloat16) for _ in range(queries))
    monkeypatch.delenv(kernels.ATTN_RES_ROW_MAJOR, raising=False)
    one = kernels.normed_attention_residual(sources, query, norms, 1e-6, None)
    monkeypatch.setenv(kernels.ATTN_RES_ROW_MAJOR, "1")
    two = kernels.normed_attention_residual(sources, query, norms, 1e-6, None)
    assert torch.equal(one, two)


def test_time_row_major(monkeypatch):
    from resin_models_cuda.inkling2 import triton as kernels
    out = {}
    for n_sources, queries in ((7, 4), (7, 3), (4, 3), (7, 1)):
        sources, query, _ = _case(n_sources, queries)
        for flag in ("0", "1"):
            monkeypatch.setenv(kernels.ATTN_RES_ROW_MAJOR, flag)
            kernels.block_attention_residual(sources, query, True, None)
            got = []
            for _ in range(3):
                torch.cuda.synchronize()
                t = time.perf_counter()
                for _ in range(10):
                    kernels.block_attention_residual(sources, query, True, None)
                torch.cuda.synchronize()
                got.append(round((time.perf_counter() - t) / 10 * 1e3, 4))
            out[f"s{n_sources}_q{queries}_rowmajor{flag}"] = got
    print("ATTN_RES_ORDER_TIME", json.dumps(out), flush=True)
