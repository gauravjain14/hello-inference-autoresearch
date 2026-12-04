"""Review probes for hazards the engine op test does not reach, run against the K1 kernel's own kernel_fn (variant from
ARC_REVIEW_K1_VARIANT, default the committed module). Reference: the kar task's contract (kar/tasks/K1_sparse_mla/
reference.py, fp32 math on exactly dequantized rows).

Most probes compare the kernel with itself on the same row contents placed differently in memory (a page view that
spans > 2 GiB, 128 vs 64 rows per page, an unaligned base). The kernel's arithmetic does not depend on where a row
lives, so those outputs must be bit-identical; any address bug shows as a difference (or a fault)."""
import os
import sys
from pathlib import Path

import pytest
import torch

TASK = Path(__file__).resolve().parents[1] / "tasks" / "K1_sparse_mla"
for path in (os.environ.get("ARC_REVIEW_K1TASK", ""), "/opt/review/k1task", str(TASK)):
    if path and os.path.exists(os.path.join(path, "reference.py")):
        sys.path.insert(0, path)
        break

from k1_variants import kernel_module  # noqa: E402
from reference import reference  # noqa: E402
from v41fmt import FP4_ROW, FP8_ROW, quant_fp4_rows, quant_fp8_rows, yarn_cos_sin  # noqa: E402

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")
DEV = torch.device("cuda", 0)
SCALE = 512 ** -0.5
ENGINE_PAGE = 43 * 128 * FP8_ROW   # one slab page of the engine's window group: 43 layers x 128 rows x 528 B


def rel_l2(a, b):
    a, b = a.float(), b.float()
    return float((a - b).norm() / b.norm().clamp_min(1e-30))


def view(storage, pages, tokens, row, page_stride, offset):
    return storage.as_strided((pages, tokens, 1, row), (page_stride, row, row, 1), offset)


def dense(rows_u8, tokens):
    """The same rows in a compact contiguous [pages, tokens, 1, row] cache."""
    pages = rows_u8.shape[0] // tokens
    return rows_u8.reshape(pages, tokens, 1, rows_u8.shape[-1]).clone()


def inputs(g, rows, n_win, n_ext, width=512, q_scale=1.0):
    q = (torch.randn(rows, 64, 512, generator=g, device=DEV) * q_scale).bfloat16()
    positions = torch.randint(200, 8000, (rows,), generator=g, device=DEV).int()
    win_idx = torch.randint(0, n_win, (rows, 128), generator=g, device=DEV).int()
    win_idx[:, :9] = -1
    ext_idx = torch.randint(0, n_ext, (rows, width), generator=g, device=DEV).int()
    ext_idx[:, width * 7 // 8:] = -1
    sink = torch.randn(64, generator=g, device=DEV) * 2
    return q, positions, yarn_cos_sin(8192).to(DEV), win_idx, ext_idx, sink


def test_address_invariance_large_pool():
    """Window and FP4 views laid out like the engine slab (page stride = 43 layers x 128 x 528 B, layer offsets), with
    every referenced row in pages whose byte offset is beyond 2^31: output must equal the compact-pool output bit for
    bit. The engine's real pool is tens of GB, so every decode step addresses rows past 2 GiB."""
    k1 = kernel_module()
    g = torch.Generator(device=DEV).manual_seed(7)
    pages, first = 760, 745                                     # rows live in pages 745..759 (> 2^31 bytes in)
    assert first * ENGINE_PAGE > 2 ** 31
    storage = torch.zeros(pages * ENGINE_PAGE, dtype=torch.uint8, device=DEV)
    win = view(storage, pages, 128, FP8_ROW, ENGINE_PAGE, 40 * 128 * FP8_ROW)     # layer 40's window slot
    ext = view(storage, pages, 128, FP4_ROW, ENGINE_PAGE, 3 * 128 * FP8_ROW)      # an unused slot, FP4 rows
    n = (pages - first) * 128
    w_rows = quant_fp8_rows(torch.randn(n, 512, generator=g, device=DEV))
    e_rows = quant_fp4_rows(torch.randn(n, 512, generator=g, device=DEV))
    win[first:].copy_(w_rows.view(pages - first, 128, 1, FP8_ROW))
    ext[first:].copy_(e_rows.view(pages - first, 128, 1, FP4_ROW))
    q, pos, cs, wi, ei, sink = inputs(g, 30, n, n)
    shift = first * 128
    big = k1.kernel_fn(q, pos, cs, win, torch.where(wi >= 0, wi + shift, -1), ext,
                       torch.where(ei >= 0, ei + shift, -1), sink, SCALE)
    small = k1.kernel_fn(q, pos, cs, dense(w_rows, 128), wi, dense(e_rows, 128), ei, sink, SCALE)
    ref = reference(q, pos, cs, dense(w_rows, 128), wi, dense(e_rows, 128), ei, sink, SCALE)
    torch.cuda.synchronize()
    print({"rel_l2_vs_ref": rel_l2(small, ref), "max_abs_big_vs_small": float((big.float() - small.float()).abs().max())})
    assert rel_l2(small, ref) < 1e-2
    assert torch.equal(big, small)


def test_fp4_128_rows_per_page_and_unaligned_base():
    """C1 layers keep 128 FP4 rows per page (the op test only covers 64); and a cache whose base is not 16-byte
    aligned takes the byte-load path (ALIGN=False), which no test reaches. Both must equal the 64-row aligned layout."""
    k1 = kernel_module()
    g = torch.Generator(device=DEV).manual_seed(11)
    n = 24 * 128
    w_rows = quant_fp8_rows(torch.randn(n, 512, generator=g, device=DEV))
    e_rows = quant_fp4_rows(torch.randn(n, 512, generator=g, device=DEV))
    q, pos, cs, wi, ei, sink = inputs(g, 12, n, n)
    base = k1.kernel_fn(q, pos, cs, dense(w_rows, 128), wi, dense(e_rows, 64), ei, sink, SCALE)
    # 128 FP4 rows per page, strided pages, nonzero offset (kar inputs' C1 geometry)
    st = torch.zeros(24 * 202752 + 3 * 64 * FP4_ROW, dtype=torch.uint8, device=DEV)
    c1 = view(st, 24, 128, FP4_ROW, 202752, 3 * 64 * FP4_ROW)
    c1.copy_(e_rows.view(24, 128, 1, FP4_ROW))
    out_c1 = k1.kernel_fn(q, pos, cs, dense(w_rows, 128), wi, c1, ei, sink, SCALE)
    # both caches at an odd byte offset
    sw = torch.zeros(24 * 128 * FP8_ROW * 2 + 1, dtype=torch.uint8, device=DEV)
    w_odd = view(sw, 24, 128, FP8_ROW, 128 * FP8_ROW * 2, 1)
    w_odd.copy_(w_rows.view(24, 128, 1, FP8_ROW))
    se = torch.zeros(48 * 64 * FP4_ROW + 3, dtype=torch.uint8, device=DEV)
    e_odd = view(se, 48, 64, FP4_ROW, 64 * FP4_ROW, 3)
    e_odd.copy_(e_rows.view(48, 64, 1, FP4_ROW))
    assert w_odd.data_ptr() % 16 and e_odd.data_ptr() % 16
    out_odd = k1.kernel_fn(q, pos, cs, w_odd, wi, e_odd, ei, sink, SCALE)
    ref = reference(q, pos, cs, dense(w_rows, 128), wi, dense(e_rows, 64), ei, sink, SCALE)
    torch.cuda.synchronize()
    print({"rel_l2_vs_ref": rel_l2(base, ref)})
    assert rel_l2(base, ref) < 1e-2
    assert torch.equal(out_c1, base)
    assert torch.equal(out_odd, base)


@pytest.mark.parametrize("splits", [None, 1, 5])
def test_split_combine_edges(splits, monkeypatch):
    """One request (6 rows, the split-KV regime) with: a row with no key at all (exact 0), a window-only row (its
    FP4 splits are all -1), an FP4-only row (window splits empty), and q x 8 (near one-hot); then a dominant sink
    (+25). Auto, forced single split and forced 5 splits must all match the reference."""
    k1 = kernel_module()
    monkeypatch.setattr(k1, "SPLIT_OVERRIDE", splits)
    g = torch.Generator(device=DEV).manual_seed(13)
    n = 16 * 128
    w_rows = quant_fp8_rows(torch.randn(n, 512, generator=g, device=DEV))
    e_rows = quant_fp4_rows(torch.randn(n, 512, generator=g, device=DEV))
    win, ext = dense(w_rows, 128), dense(e_rows, 64)
    for q_scale, sink_shift in ((1.0, 0.0), (8.0, 0.0), (1.0, 25.0)):
        q, pos, cs, wi, ei, sink = inputs(g, 6, n, n, q_scale=q_scale)
        sink = sink + sink_shift
        wi[0], ei[0] = -1, -1          # no key: output must be exactly 0
        ei[1] = -1                     # window only
        wi[2] = -1                     # compressed only
        out = k1.kernel_fn(q, pos, cs, win, wi, ext, ei, sink, SCALE)
        ref = reference(q, pos, cs, win, wi, ext, ei, sink, SCALE)
        torch.cuda.synchronize()
        errs = [rel_l2(out[r], ref[r]) for r in range(1, 6)]
        print({"splits": splits, "q_scale": q_scale, "sink_shift": sink_shift, "row_rel_l2": errs})
        assert float(out[0].abs().max()) == 0.0
        assert not torch.isnan(out.float()).any()
        assert max(errs) < 1e-2


def test_graph_two_calls_and_concurrent_streams():
    """The Q workspace (written by every split of a row, re-read after a CTA barrier) and the split partials are
    allocated per call: two K1 calls captured in one graph and replayed on new data, and two calls racing on two
    streams, must each equal eager bit for bit."""
    k1 = kernel_module()
    g = torch.Generator(device=DEV).manual_seed(17)
    n = 16 * 128
    win = dense(quant_fp8_rows(torch.randn(n, 512, generator=g, device=DEV)), 128)
    ext = dense(quant_fp4_rows(torch.randn(n, 512, generator=g, device=DEV)), 64)
    a = list(inputs(g, 6, n, n))
    b = list(inputs(g, 6, n, n))

    def call(x):
        q, pos, cs, wi, ei, sink = x
        return k1.kernel_fn(q, pos, cs, win, wi, ext, ei, sink, SCALE)

    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        call(a), call(b)                                        # compile outside capture
    torch.cuda.current_stream().wait_stream(side)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out_a, out_b = call(a), call(b)
    for x in (a, b):                                            # new data in the captured buffers
        x[0].copy_(torch.randn(x[0].shape, generator=g, device=DEV).bfloat16())
        x[3].copy_(torch.randint(0, n, x[3].shape, generator=g, device=DEV).int())
    graph.replay()
    torch.cuda.synchronize()
    eager_a, eager_b = call(a), call(b)
    assert torch.equal(out_a, eager_a) and torch.equal(out_b, eager_b)
    # two streams, no ordering between them
    s1, s2 = torch.cuda.Stream(), torch.cuda.Stream()
    s1.wait_stream(torch.cuda.current_stream())
    s2.wait_stream(torch.cuda.current_stream())
    results = []
    for _ in range(4):
        with torch.cuda.stream(s1):
            ra = call(a)
        with torch.cuda.stream(s2):
            rb = call(b)
        results.append((ra, rb))
    torch.cuda.synchronize()
    assert all(torch.equal(ra, eager_a) and torch.equal(rb, eager_b) for ra, rb in results)
