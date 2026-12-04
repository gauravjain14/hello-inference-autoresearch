"""The far-history loop of the SM90 relative-bias attention gives the same bits as the loop it skips.

Without a GPU the kernels run in the Triton interpreter, so this file then needs its own process (Triton reads the
setting at import). On an H200 the compiled kernels are compared at the model's shapes and timed; the times are printed,
and written to INKLING_LONGREAD_REPORT when it is set.
"""

import json
import os
import sys
import time

import pytest
import torch

if not torch.cuda.is_available() and "triton" not in sys.modules:
    os.environ.setdefault("TRITON_INTERPRET", "1")

from resin_models_cuda.inkling2 import attention_sm90 as A  # noqa: E402

CUDA = torch.cuda.is_available()
INTERPRET = os.environ.get("TRITON_INTERPRET") == "1"
pytestmark = pytest.mark.skipif(not (CUDA or INTERPRET), reason="needs a GPU or TRITON_INTERPRET=1")
DEVICE = "cuda" if CUDA else "cpu"
# The interpreter does not read BF16 values correctly, so the CPU runs the same kernel source on FP32 tensors. The BF16
# arithmetic is tested on the GPU only.
DTYPE = torch.bfloat16 if CUDA else torch.float32
PAGE = 128


class _Fp32Torch:
    """`torch` as _launch sees it on the CPU: its BF16 cache check accepts the FP32 cache above."""

    bfloat16 = torch.float32

    def __getattr__(self, name):
        return getattr(torch, name)


def _case(context, queries, *, heads, kv_heads, dim, extent, seed=0, requests=1, device=DEVICE):
    """Random paged K/V for `requests` sequences of `context` keys whose last `queries` keys are the query rows."""
    generator = torch.Generator(device=device).manual_seed(seed)

    def normal(*shape, scale=1.0):
        # BF16 values either way: FP32 on the CPU holds exactly what a BF16 cache would.
        value = (torch.randn(shape, generator=generator, device=device) * scale).to(torch.bfloat16)
        return value.to(DTYPE)

    pages = -(-context // PAGE)
    pool = pages * requests + 3  # pages are not in order: the table shuffles them
    table = torch.randperm(pool, generator=generator, device=device)[: pages * requests].int().view(requests, pages)
    storage = normal(pool, 2, PAGE, kv_heads, dim)
    keys, values = storage.unbind(1)
    tokens = queries * requests
    return dict(
        q=normal(tokens, heads, dim),
        keys=keys,
        values=values,
        relative=normal(tokens, heads, extent, scale=0.5),
        page_table=table,
        seqused_k=torch.full((requests,), context, dtype=torch.int32, device=device),
        cu_seqlens_q=torch.arange(requests + 1, dtype=torch.int32, device=device) * queries,
        max_query_len=queries,
    )


def _run(case, *, far, splits, monkeypatch):
    monkeypatch.setenv(A.FAR_LOOP, "1" if far else "0")
    if not CUDA:
        monkeypatch.setattr(A, "torch", _Fp32Torch())
    tokens, heads, dim = case["q"].shape
    common = {k: case[k] for k in ("page_table", "seqused_k", "cu_seqlens_q", "max_query_len")}
    if splits == 1:
        out = case["q"].new_full((tokens, heads, dim), 7.0, dtype=torch.float32)
        lse = case["q"].new_full((heads, tokens), 7.0, dtype=torch.float32)
        mode = A.MODE_OUT_LSE
    else:
        out = case["q"].new_full((splits, tokens, heads, dim), 7.0, dtype=torch.float32)
        lse = case["q"].new_full((splits, tokens, heads), 7.0, dtype=torch.float32)
        mode = A.MODE_PARTIAL
    A._launch(case["q"], case["keys"], case["values"], out, lse, case["relative"], None, None, softmax_scale=0.1,
              window=0, num_splits=splits, mode=mode, **common)
    return out, lse


def _exact(case, rows):
    """The same attention in FP64 for the query rows `rows`: (output [rows, heads, dim], natural-log LSE [heads, rows])."""
    tokens, heads, dim = case["q"].shape
    group = heads // case["keys"].shape[2]
    extent = case["relative"].shape[-1]
    out = torch.empty(len(rows), heads, dim, device=DEVICE, dtype=torch.float64)
    lse = torch.empty(heads, len(rows), device=DEVICE, dtype=torch.float64)
    starts = case["cu_seqlens_q"].tolist()
    for i, row in enumerate(rows):
        request = next(r for r in range(len(starts) - 1) if starts[r] <= row < starts[r + 1])
        context = int(case["seqused_k"][request])
        position = context - (starts[request + 1] - starts[request]) + row - starts[request]
        keys = torch.arange(position + 1, device=DEVICE)  # causal: the keys up to the query's own
        page, slot = case["page_table"][request][keys // PAGE].long(), keys % PAGE
        k, v = (case[name][page, slot].double().repeat_interleave(group, dim=1) for name in ("keys", "values"))
        score = torch.einsum("khd,hd->hk", k, case["q"][row].double()) * 0.1
        near = min(extent, position + 1)  # the bias of distance 0 is the query's own key, the last one
        score[:, -near:] += case["relative"][row, :, :near].double().flip(-1)
        lse[:, i] = torch.logsumexp(score, 1)
        out[i] = torch.einsum("hk,khd->hd", torch.softmax(score, 1), v)
    return out, lse


DIFFERENCES = []  # every GPU comparison: (test, new - old, old - exact, new - exact), printed at the end of the file's run


def _assert_same(case, splits, monkeypatch, rows=None):
    """CPU: the two loops give the same bits. GPU: the compiled kernels may round differently, so each is held against
    the attention computed in FP64 (one split): the new loop may not be less exact than the old one."""
    old = _run(case, far=False, splits=splits, monkeypatch=monkeypatch)
    new = _run(case, far=True, splits=splits, monkeypatch=monkeypatch)
    for a, b in zip(old, new, strict=True):
        assert not (a == 7.0).any() and not (b == 7.0).any()  # every element was written
        assert torch.isfinite(a[a != float("-inf")]).all()
        assert torch.equal(torch.isinf(a), torch.isinf(b))  # an empty split is empty for both
    if not CUDA:
        for a, b in zip(old, new, strict=True):
            assert torch.equal(a, b), f"max difference {(a - b).abs().nan_to_num().max().item():.3e}"
        return old
    apart = [(a - b).abs().nan_to_num().max().item() for a, b in zip(old, new, strict=True)]
    errors = None
    if splits == 1:
        rows = rows or sorted({0, 1, case["q"].shape[0] // 2, case["q"].shape[0] - 1} & set(range(case["q"].shape[0])))
        out, lse = _exact(case, rows)
        errors = [((got[0][rows].double() - out).abs().max().item(), (got[1][:, rows].double() - lse).abs().max().item())
                  for got in (old, new)]
    DIFFERENCES.append({"test": os.environ.get("PYTEST_CURRENT_TEST", "").split("::")[-1], "apart": apart, "exact": errors})
    if errors:
        for mine, theirs in zip(errors[1], errors[0], strict=True):
            # Not worse than the old loop's own rounding error by more than a tenth.
            assert mine <= 1.1 * theirs + 1e-9, f"new {mine:.3e}, old {theirs:.3e} from the exact answer"
    else:  # split partials have no exact counterpart here: a rounding difference only
        assert max(apart) <= 1e-5, apart
    return old


SMALL = dict(heads=6, kv_heads=2, dim=16)
# Where the far loop starts and ends: shorter than the bias extent, exactly on it, one past it, unaligned, at and around
# page, key-block and query-tile edges, and behind a cached prefix of 1,000-odd tokens.
EXTENT = 32
CONTEXTS = [5, EXTENT - 1, EXTENT, EXTENT + 1, EXTENT + 63, EXTENT + 64, EXTENT + 65, 127, 128, 129, 255, 256, 257, 511,
            513, 640, 1001, 1024, 1025]


@pytest.mark.parametrize("queries", [1, 5, 43, 60])
@pytest.mark.parametrize("context", CONTEXTS)
def test_far_loop_equals_the_full_loop(context, queries, monkeypatch):
    if queries > context:
        queries = context
    case = _case(context, queries, extent=EXTENT, seed=context * 7 + queries, **SMALL)
    _assert_same(case, 1, monkeypatch)


@pytest.mark.parametrize("splits", [2, 3, 5])
@pytest.mark.parametrize("context,queries", [(1025, 2), (640, 7), (257, 3), (EXTENT + 1, 1), (2049, 4)])
def test_far_loop_equals_the_full_loop_when_key_blocks_are_split(context, queries, splits, monkeypatch):
    case = _case(context, queries, extent=EXTENT, seed=context + splits, **SMALL)
    _assert_same(case, splits, monkeypatch)


def test_far_loop_equals_the_full_loop_for_several_requests(monkeypatch):
    case = _case(700, 45, extent=EXTENT, requests=3, seed=5, **SMALL)
    case["seqused_k"] = torch.tensor([700, 46, 300], dtype=torch.int32, device=DEVICE)  # one is all queries but one
    _assert_same(case, 1, monkeypatch)


@pytest.mark.parametrize("context,queries", [(5, 2), (33, 33), (97, 43), (160, 5), (257, 60), (513, 43)])
def test_both_loops_compute_the_attention(context, queries, monkeypatch):
    """Equality means nothing if both loops are wrong: each also agrees with the attention computed in FP64."""
    case = _case(context, queries, extent=EXTENT, seed=context, **SMALL)
    out, lse = _exact(case, list(range(queries)))
    for far in (False, True):
        got, got_lse = _run(case, far=far, splits=1, monkeypatch=monkeypatch)
        torch.testing.assert_close(got.double(), out, atol=2e-2, rtol=0)
        torch.testing.assert_close(got_lse.double(), lse, atol=2e-2, rtol=0)


def test_the_skipped_bias_really_mattered_near_by(monkeypatch):
    """A control: with the bias blown up, the near keys move the output, so equality above is not for lack of bias."""
    case = _case(600, 50, extent=EXTENT, seed=9, **SMALL)
    (out, _) = _assert_same(case, 1, monkeypatch)
    case["relative"] = case["relative"] + 4.0
    (moved, _) = _assert_same(case, 1, monkeypatch)
    assert (out - moved).abs().max().item() > 1e-2


def test_a_wrong_far_loop_is_caught(monkeypatch):
    """A control: keys beyond the extent change the answer, so a loop that dropped them would differ."""
    case = _case(600, 50, extent=EXTENT, seed=11, **SMALL)
    out, _ = _run(case, far=True, splits=1, monkeypatch=monkeypatch)
    case["values"][case["page_table"][0, 0]] += 1.0  # in place: the first page, 600 - 128 keys back from the last query
    changed, _ = _run(case, far=True, splits=1, monkeypatch=monkeypatch)
    assert (out - changed).abs().max().item() > 1e-3


def test_the_far_loop_is_off_unless_it_is_asked_for(monkeypatch):
    monkeypatch.delenv(A.FAR_LOOP, raising=False)
    assert not A.far_loop()
    for value, on in (("0", False), ("", False), ("yes", False), ("1", True)):
        monkeypatch.setenv(A.FAR_LOOP, value)
        assert A.far_loop() is on


gpu = pytest.mark.skipif(not CUDA, reason="needs a GPU")
REAL = dict(heads=24, kv_heads=8, dim=128, extent=1024)


@gpu
@pytest.mark.parametrize("queries", [8, 1000, 1024, 4096, 8192])
@pytest.mark.parametrize("context", [900, 1023, 1024, 1025, 2048, 8192, 8193, 12345, 65536 + 37])
def test_far_loop_equals_the_full_loop_at_the_models_shapes(context, queries, monkeypatch):
    queries = min(queries, context)
    case = _case(context, queries, seed=context + queries, **REAL)
    _assert_same(case, 1, monkeypatch)


@gpu
@pytest.mark.parametrize("context", [100_000, 437_248])
def test_far_loop_equals_the_full_loop_on_a_deep_chunk(context, monkeypatch):
    _assert_same(_case(context, 8192, seed=3, **REAL), 1, monkeypatch)


@gpu
def test_report_the_differences():
    """After the comparisons above: how far apart the two loops are, and how far each is from the exact answer."""
    assert DIFFERENCES
    worst = {"cases": len(DIFFERENCES),
             "bit_equal": sum(max(d["apart"]) == 0 for d in DIFFERENCES),
             "apart_output": max(d["apart"][0] for d in DIFFERENCES),
             "apart_lse": max(d["apart"][1] for d in DIFFERENCES)}
    exact = [d["exact"] for d in DIFFERENCES if d["exact"]]
    for i, name in enumerate(("output", "lse")):
        worst[f"old_error_{name}"] = max(e[0][i] for e in exact)
        worst[f"new_error_{name}"] = max(e[1][i] for e in exact)
        worst[f"new_error_higher_{name}"] = sum(e[1][i] > e[0][i] for e in exact)
    print("DIFFERENCES", json.dumps(worst), flush=True)


@gpu
def test_time_the_two_loops(monkeypatch):
    """One 8,192-query global-attention launch at several depths, old/new/old/new in this process."""
    rows = []
    for context in (8192, 99_000, 315_000, 437_248, 689_000):
        case = _case(context, 8192, seed=1, **REAL)
        times = {"old": [], "new": []}
        for far in (False, True):  # compile, unmeasured
            _run(case, far=far, splits=1, monkeypatch=monkeypatch)
        for _ in range(2):
            for far, name in ((False, "old"), (True, "new")):
                torch.cuda.synchronize()
                started = time.perf_counter()
                for _ in range(3):
                    _run(case, far=far, splits=1, monkeypatch=monkeypatch)
                torch.cuda.synchronize()
                times[name].append((time.perf_counter() - started) / 3)
        rows.append({"context": context, "queries": 8192, **{k: [round(t * 1e3, 2) for t in v] for k, v in times.items()}})
        print(rows[-1], flush=True)
        del case
        torch.cuda.empty_cache()
    if os.environ.get("INKLING_LONGREAD_REPORT"):
        with open(os.environ["INKLING_LONGREAD_REPORT"], "w") as out:
            json.dump(rows, out, indent=1)


# ---- RESIN_INKLING_FAR_FA: the band within the bias extent here, the keys beyond it in FlashAttention-4, merged -------
def _torch_far(q, keys, values, *, page_table, seqused_k, cu_seqlens_q, max_query_len, softmax_scale, extent):
    """far_flash's contract in FP64 (for the interpreter, which cannot run FlashAttention-4): each query's attention to
    the keys at least `extent` behind it; output in q's dtype `(T, H, D)`, natural-log LSE `(T, H)`, -inf for none."""
    tokens, heads, dim = q.shape
    group = heads // keys.shape[2]
    out = torch.zeros(tokens, heads, dim, dtype=q.dtype, device=q.device)
    lse = torch.full((tokens, heads), float("-inf"), dtype=torch.float32, device=q.device)
    starts = cu_seqlens_q.tolist()
    for r in range(len(starts) - 1):
        context, length = int(seqused_k[r]), starts[r + 1] - starts[r]
        for i in range(length):
            last = context - length + i - extent  # the newest key at least `extent` behind the query
            if last < 0:
                continue
            ks = torch.arange(last + 1, device=q.device)
            page, slot = page_table[r][ks // PAGE].long(), ks % PAGE
            k, v = (t[page, slot].double().repeat_interleave(group, dim=1) for t in (keys, values))
            score = torch.einsum("khd,hd->hk", k, q[starts[r] + i].double()) * softmax_scale
            lse[starts[r] + i] = torch.logsumexp(score, 1).float()
            out[starts[r] + i] = torch.einsum("hk,khd->hd", torch.softmax(score, 1), v).to(q.dtype)
    return out, lse


def _merged(case, monkeypatch, far=None):
    """The FAR_FA path's attention before the gate: FP32 output `(T, H, D)` and natural-log LSE `(H, T)`."""
    if not CUDA:
        monkeypatch.setattr(A, "torch", _Fp32Torch())
    common = {k: case[k] for k in ("page_table", "seqused_k", "cu_seqlens_q", "max_query_len")}
    partials, lse = A.split_far_attention(case["q"], case["keys"], case["values"], case["relative"], softmax_scale=0.1,
                                          far=far or A.far_flash, **common)
    tokens, heads, dim = case["q"].shape
    if CUDA and dim >= 32:  # the engine's merge (its output block is at least 32 wide: the model's dim is 128)
        out = torch.empty(tokens, heads * dim, dtype=torch.float32, device=DEVICE)
        A._combine(partials, lse, None, None, out)
        out = out.view(tokens, heads, dim)
    else:  # _combine is PTX the interpreter cannot run, and the small shapes' dim is 16: the same merge in torch
        top = lse.max(0).values
        w = torch.exp2(lse - torch.where(torch.isinf(top), 0.0, top))
        total = w.sum(0)
        out = torch.where(w[..., None] > 0, partials, 0.0).mul(w[..., None]).sum(0) / torch.where(
            total == 0, 1.0, total)[..., None]
    return out, torch.logsumexp(lse * 0.6931471805599453, 0).t()


@pytest.mark.parametrize("context,queries", [(5, 2), (EXTENT, 3), (EXTENT + 1, 1), (97, 43), (257, 60), (640, 7),
                                             (1025, 43)])
def test_the_band_and_the_far_part_together_are_the_attention(context, queries, monkeypatch):
    """Exact: the band within the extent (with its bias) and the keys beyond it (no bias) are disjoint and cover every
    key a query sees; merged by their LSEs they are the attention, against FP64 (a torch far part here)."""
    queries = min(queries, context)
    case = _case(context, queries, extent=EXTENT, seed=context * 3 + queries, **SMALL)
    got, got_lse = _merged(case, monkeypatch, far=_torch_far)
    out, lse = _exact(case, list(range(queries)))
    torch.testing.assert_close(got.double(), out, atol=2e-3, rtol=0)
    torch.testing.assert_close(got_lse.double(), lse, atol=2e-3, rtol=0)


def test_the_merge_holds_for_several_requests_and_padding_rows(monkeypatch):
    case = _case(700, 45, extent=EXTENT, requests=3, seed=6, **SMALL)
    case["seqused_k"] = torch.tensor([700, 46, 50], dtype=torch.int32, device=DEVICE)  # two barely past the queries
    pad = torch.zeros(5, *case["q"].shape[1:], dtype=case["q"].dtype, device=DEVICE)  # rows past the last request
    case["q"], case["relative"] = torch.cat([case["q"], pad]), torch.cat([case["relative"], pad[..., :1].expand(
        -1, -1, EXTENT)])
    got, got_lse = _merged(case, monkeypatch, far=_torch_far)
    rows = list(range(135))
    out, lse = _exact(case, rows)
    torch.testing.assert_close(got[:135].double(), out, atol=2e-3, rtol=0)
    torch.testing.assert_close(got_lse[:, :135].double(), lse, atol=2e-3, rtol=0)
    assert torch.equal(got[135:], torch.zeros_like(got[135:]))  # padding weighs nothing and comes out zero


def test_a_far_part_that_dropped_keys_is_caught(monkeypatch):
    """A control: a far part one key short changes the answer."""
    case = _case(600, 50, extent=EXTENT, seed=12, **SMALL)

    def short(*a, extent, **kw):
        return _torch_far(*a, extent=extent + 1, **kw)
    got, _ = _merged(case, monkeypatch, far=short)
    out, _ = _exact(case, list(range(50)))
    assert (got.double() - out).abs().max().item() > 1e-3


def test_far_fa_is_off_unless_it_is_asked_for(monkeypatch):
    monkeypatch.delenv(A.FAR_FA, raising=False)
    assert not A.far_fa()
    for value, on in (("0", False), ("", False), ("yes", False), ("1", True)):
        monkeypatch.setenv(A.FAR_FA, value)
        assert A.far_fa() is on


FAR_FA_REPORT = []  # GPU: per case, each path's largest error from the FP64 answer


@gpu
@pytest.mark.parametrize("context,queries", [(900, 900), (1024, 1000), (1025, 1025), (2048, 2048), (16_384, 8192),
                                             (82_000, 8192), (315_000, 8192)])
def test_far_fa_is_the_attention_at_the_models_shapes(context, queries, monkeypatch):
    """FlashAttention-4's far part and this kernel's band, merged, against FP64; beside the single loop's own error."""
    case = _case(context, queries, seed=context + 1, **REAL)
    rows = sorted({0, 1, queries // 2, queries - 1})
    out, lse = _exact(case, rows)
    got, got_lse = _merged(case, monkeypatch)
    old, old_lse = _run(case, far=False, splits=1, monkeypatch=monkeypatch)
    err = {"context": context, "queries": queries,
           "far_fa": [(got[rows].double() - out).abs().max().item(), (got_lse[:, rows].double() - lse).abs().max().item()],
           "single_loop": [(old[rows].double() - out).abs().max().item(),
                           (old_lse[:, rows].double() - lse).abs().max().item()]}
    FAR_FA_REPORT.append(err)
    print("FAR_FA_ERROR", json.dumps(err), flush=True)
    # The far part comes back in BF16 (FlashAttention-4 on SM90 writes no FP32 output): one more rounding than the loop.
    assert err["far_fa"][0] <= max(4 * err["single_loop"][0], 8e-3) and err["far_fa"][1] <= max(4 * err["single_loop"][1], 1e-3)


def _gated_case(case):
    tokens, heads, dim = case["q"].shape
    g = torch.Generator(device=DEVICE).manual_seed(77)
    gate = torch.randn(tokens, heads * dim, generator=g, device=DEVICE).to(torch.bfloat16)
    sinks = torch.randn(tokens, heads, generator=g, device=DEVICE).to(torch.bfloat16)
    return gate, sinks


def _attend(case, gate, sinks):
    common = {k: case[k] for k in ("page_table", "seqused_k", "cu_seqlens_q", "max_query_len")}
    return A.relative_attention(case["q"], case["keys"], case["values"], case["relative"], gate, sinks,
                                softmax_scale=0.1, window_left=None, **common)


@gpu
@pytest.mark.parametrize("context,queries,requests", [(16_384, 8192, 1), (82_000, 8192, 1), (5000, 700, 3)])
def test_far_fa_gives_the_engine_the_same_output(context, queries, requests, monkeypatch):
    """Through relative_attention (the gate and sink applied): FAR_FA on against the single loop, in BF16."""
    case = _case(context, queries, seed=context, requests=requests, **REAL)
    gate, sinks = _gated_case(case)
    monkeypatch.setenv(A.FAR_LOOP, "0")
    monkeypatch.setenv(A.FAR_FA, "0")
    before = _attend(case, gate, sinks)
    monkeypatch.setenv(A.FAR_FA, "1")
    after = _attend(case, gate, sinks)
    diff = (after.float() - before.float()).abs()
    print("FAR_FA_GATED", json.dumps({"context": context, "queries": queries, "requests": requests,
                                      "max": diff.max().item(), "mean": diff.mean().item()}), flush=True)
    assert diff.max().item() <= 3e-2 and diff.mean().item() <= 1e-3


@gpu
def test_time_far_fa(monkeypatch):
    """One 8,192-query full-history launch through relative_attention at several depths: the single loop, the far loop,
    and FAR_FA; and FAR_FA's two parts alone (the band here, the far part in FlashAttention-4). Milliseconds."""
    rows = []
    for context in (16_384, 82_000, 315_000, 437_248):
        case = _case(context, 8192, seed=1, **REAL)
        gate, sinks = _gated_case(case)
        common = {k: case[k] for k in ("page_table", "seqused_k", "cu_seqlens_q", "max_query_len")}
        paths = {
            "single_loop": ({"RESIN_INKLING_FAR_LOOP": "0", "RESIN_INKLING_FAR_FA": "0"}, lambda: _attend(case, gate, sinks)),
            "far_loop": ({"RESIN_INKLING_FAR_LOOP": "1", "RESIN_INKLING_FAR_FA": "0"}, lambda: _attend(case, gate, sinks)),
            "far_fa": ({"RESIN_INKLING_FAR_LOOP": "0", "RESIN_INKLING_FAR_FA": "1"}, lambda: _attend(case, gate, sinks)),
            "far_fa_far_part": ({}, lambda: A.far_flash(case["q"], case["keys"], case["values"], softmax_scale=0.1,
                                                        extent=1024, **common)),
            "far_fa_band": ({}, lambda: A._launch(
                case["q"], case["keys"], case["values"],
                torch.empty(2, 8192, 24, 128, dtype=torch.float32, device=DEVICE),
                torch.empty(2, 8192, 24, dtype=torch.float32, device=DEVICE), case["relative"], None, None,
                softmax_scale=0.1, window=1024, num_splits=1, mode=A.MODE_PARTIAL, **common)),
        }
        times = {}
        for name, (env, call) in paths.items():
            for k, v in env.items():
                monkeypatch.setenv(k, v)
            call()  # compile, unmeasured
            got = []
            for _ in range(3):
                torch.cuda.synchronize()
                started = time.perf_counter()
                for _ in range(3):
                    call()
                torch.cuda.synchronize()
                got.append(round((time.perf_counter() - started) / 3 * 1e3, 2))
            times[name] = got
        rows.append({"context": context, "queries": 8192, **times})
        print("FAR_FA_TIME", json.dumps(rows[-1]), flush=True)
        del case
        torch.cuda.empty_cache()
    if os.environ.get("INKLING_LONGREAD_REPORT"):
        with open(os.environ["INKLING_LONGREAD_REPORT"], "w") as out:
            json.dump({"times": rows, "errors": FAR_FA_REPORT}, out, indent=1)


# ---- RESIN_INKLING_SHEAR_BIAS: the bias in vLLM's sheared layout, read from a 128-aligned base ------------------------
def _launch_with(case, monkeypatch, *, shear, window=0, splits=1, far=False):
    """One launch of the target kernel on `case`, the bias read sheared or by distance: (out, lse)."""
    monkeypatch.setenv(A.SHEAR_BIAS, "1" if shear else "0")
    monkeypatch.setenv(A.FAR_LOOP, "1" if far else "0")
    if not CUDA:
        monkeypatch.setattr(A, "torch", _Fp32Torch())
    tokens, heads, dim = case["q"].shape
    common = {k: case[k] for k in ("page_table", "seqused_k", "cu_seqlens_q", "max_query_len")}
    if splits == 1:
        out = case["q"].new_full((tokens, heads, dim), 7.0, dtype=torch.float32)
        lse = case["q"].new_full((heads, tokens), 7.0, dtype=torch.float32)
        mode = A.MODE_OUT_LSE
    else:
        out = case["q"].new_full((splits, tokens, heads, dim), 7.0, dtype=torch.float32)
        lse = case["q"].new_full((splits, tokens, heads), 7.0, dtype=torch.float32)
        mode = A.MODE_PARTIAL
    A._launch(case["q"], case["keys"], case["values"], out, lse, case["relative"], None, None, softmax_scale=0.1,
              window=window, num_splits=splits, mode=mode, **common)
    return out, lse


@pytest.mark.parametrize("context,queries,window,splits", [(5, 2, 0, 1), (97, 43, 0, 1), (300, 60, 0, 1), (257, 60, 33, 1),
                                                           (640, 7, 0, 3), (1025, 43, 0, 1), (700, 5, 33, 2)])
def test_the_sheared_bias_gives_the_same_attention(context, queries, window, splits, monkeypatch):
    """Exact: the same bias values read through another address; the outputs match the unsheared read and FP64."""
    case = _case(context, queries, extent=EXTENT, seed=context + window + splits, **SMALL)
    old = _launch_with(case, monkeypatch, shear=False, window=window, splits=splits)
    new = _launch_with(case, monkeypatch, shear=True, window=window, splits=splits)
    for a, b in zip(old, new, strict=True):
        assert not (b == 7.0).any() and torch.equal(torch.isinf(a), torch.isinf(b))
        torch.testing.assert_close(b, a, atol=1e-5, rtol=0)
    if splits == 1 and window == 0:
        out, lse = _exact(case, list(range(queries)))
        torch.testing.assert_close(new[0].double(), out, atol=2e-2, rtol=0)


def test_the_sheared_bias_really_carries_the_bias(monkeypatch):
    """A control: a changed bias changes the sheared read's output."""
    case = _case(600, 50, extent=EXTENT, seed=13, **SMALL)
    out, _ = _launch_with(case, monkeypatch, shear=True)
    case["relative"] = case["relative"] + 4.0
    moved, _ = _launch_with(case, monkeypatch, shear=True)
    assert (out - moved).abs().max().item() > 1e-2


SHEAR_REPORT = []


@gpu
@pytest.mark.parametrize("context,queries,window,splits", [(16_384, 8192, 0, 1), (82_000, 8192, 0, 1), (82_000, 8192, 1024, 1),
                                                           (16_384, 8192, 1024, 1), (65_573, 8, 0, 4), (65_573, 8, 1024, 2),
                                                           (5000, 700, 0, 1)])
def test_the_sheared_bias_gives_the_same_attention_at_the_models_shapes(context, queries, window, splits, monkeypatch):
    case = _case(context, queries, seed=context + queries + window, **REAL)
    old = _launch_with(case, monkeypatch, shear=False, window=window, splits=splits)
    new = _launch_with(case, monkeypatch, shear=True, window=window, splits=splits)
    apart = [(a - b).abs().nan_to_num().max().item() for a, b in zip(old, new, strict=True)]
    SHEAR_REPORT.append({"context": context, "queries": queries, "window": window, "splits": splits, "apart": apart,
                         "bit_equal": all(torch.equal(a, b) for a, b in zip(old, new, strict=True))})
    print("SHEAR_EQUAL", json.dumps(SHEAR_REPORT[-1]), flush=True)
    assert max(apart) <= 1e-5, apart


def _resources(config: dict) -> dict:
    """The target kernel compiled for sm_90a with these constexprs and launch options (no GPU needed): its registers,
    spill bytes and shared memory from ptxas -v."""
    import glob
    import re
    import subprocess
    import tempfile

    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    fn = A._rel_attention_kernel
    ptrs = {"Q": "*bf16", "K": "*bf16", "V": "*bf16", "Rel": "*bf16", "BlockTable": "*i32", "SeqLens": "*i32",
            "CuSeqlensQ": "*i32", "Out": "*fp32", "Lse": "*fp32", "Gate": "*bf16", "Sink": "*bf16"}
    const = {"H": 24, "G": 3, "D": 128, "E": 1024, "PAGE": 128, "DRAFT": False, **{k: v for k, v in config.items()
                                                                                    if k not in ("num_warps", "num_stages")}}
    sig, constexprs, attrs = {}, {}, {}
    for i, n in enumerate(fn.arg_names):
        if n in const:
            sig[n], constexprs[(i,)] = "constexpr", const[n]
        elif n in ptrs:
            sig[n], attrs[(i,)] = ptrs[n], [["tt.divisibility", 16]]
        elif n == "softmax_scale":
            sig[n] = "fp32"
        else:
            sig[n] = "i32"
            if n.startswith("stride") and n != "stride_lse_h":
                attrs[(i,)] = [["tt.divisibility", 16]]
    kernel = triton.compile(ASTSource(fn=fn, signature=sig, constexprs=constexprs, attrs=attrs),
                            target=GPUTarget("cuda", 90, 32),
                            options={"num_warps": config["num_warps"], "num_stages": config["num_stages"]})
    with tempfile.NamedTemporaryFile("w", suffix=".ptx", delete=False) as f:
        f.write(kernel.asm["ptx"])
    bins = sorted(glob.glob(os.path.join(os.path.dirname(triton.__file__), "backends", "nvidia", "bin", "ptxas*")),
                  reverse=True)  # ptxas-blackwell (newer) first: Triton 3.9 writes PTX the older one refuses
    for ptxas in bins:
        r = subprocess.run([ptxas, "-arch=sm_90a", "-v", f.name, "-o", f.name + ".cubin"], capture_output=True, text=True)
        if r.returncode == 0:
            text = r.stdout + r.stderr
            regs = int(re.search(r"Used (\d+) registers", text).group(1))
            spill = re.search(r"(\d+) bytes spill stores, (\d+) bytes spill loads", text)
            return {"registers": regs, "spill_stores": int(spill.group(1)), "spill_loads": int(spill.group(2)),
                    "shared": kernel.metadata.shared, "ptxas": os.path.basename(ptxas)}
    pytest.skip("no ptxas here accepts this Triton's PTX")


import triton  # noqa: E402  (the compile check)

# The launches relative_attention makes on Hopper: prompt reading (full and windowed, unsplit, the band's partial),
# verification and decode rows split over the keys (_block_m 16/32/64 with their BLOCK_N and warps).
SHIPPED = [dict(BLOCK_M=128, BLOCK_N=64, num_warps=8, num_stages=2, WINDOW=w, MODE=m, FAR=f)
           for w, m, f in ((0, 0, False), (0, 1, False), (1024, 0, False), (1024, 1, False), (1024, 2, False),
                           (0, 0, True))] + \
          [dict(BLOCK_M=bm, BLOCK_N=bn, num_warps=4, num_stages=2, WINDOW=w, MODE=2, FAR=False)
           for bm, bn in ((64, 64), (32, 128), (16, 128)) for w in (0, 1024)]


@pytest.mark.parametrize("config", SHIPPED, ids=lambda c: "-".join(f"{k}{v}" for k, v in c.items()))
def test_shipped_configs_do_not_spill(config):
    """With the sheared bias, no shipped launch of the target kernel spills (Triton's ptxas, sm_90a). The bias read by
    distance takes 255 registers and spills 384-452 bytes in the prompt-reading launch (2026-12-04), so a change that
    brings spills back fails here before any timing."""
    if INTERPRET:
        pytest.skip("the interpreter compiles nothing")
    on = _resources({**config, "SHEAR": True})
    off = _resources({**config, "SHEAR": False})
    print("SPILLS", json.dumps({"config": config, "sheared": on, "by_distance": off}), flush=True)
    assert on["spill_stores"] == 0 and on["spill_loads"] == 0, on


@gpu
def test_time_the_sheared_bias(monkeypatch):
    """Per launch, milliseconds (median of 3x3): 8,192 queries, full history (single loop), one local window, FAR_FA's
    band and FAR_FA whole through relative_attention; the bias by distance and sheared. And the shear pass alone."""
    rows = []
    for context in (16_384, 82_000, 315_000):
        case = _case(context, 8192, seed=2, **REAL)
        gate, sinks = _gated_case(case)
        common = {k: case[k] for k in ("page_table", "seqused_k", "cu_seqlens_q", "max_query_len")}
        part = lambda: (torch.empty(2, 8192, 24, 128, dtype=torch.float32, device=DEVICE),  # noqa: E731
                        torch.empty(2, 8192, 24, dtype=torch.float32, device=DEVICE))
        calls = {
            "single_loop": lambda: _launch_with(case, monkeypatch, shear=shear),
            "local_window": lambda: _launch_with(case, monkeypatch, shear=shear, window=1024),
            "far_fa_band": lambda: A._launch(case["q"], case["keys"], case["values"], *part(), case["relative"], None,
                                             None, softmax_scale=0.1, window=1024, num_splits=1, mode=A.MODE_PARTIAL,
                                             **common),
            "far_fa": lambda: _attend(case, gate, sinks),
            "shear_pass": lambda: A.shear_bias(case["relative"], case["cu_seqlens_q"], case["seqused_k"], 8192),
        }
        row = {"context": context, "queries": 8192}
        for name, call in calls.items():
            for shear in ((False, True) if name != "shear_pass" else (True,)):
                monkeypatch.setenv(A.SHEAR_BIAS, "1" if shear else "0")
                monkeypatch.setenv(A.FAR_FA, "1" if name == "far_fa" else "0")
                monkeypatch.setenv(A.FAR_LOOP, "0")
                call()
                got = []
                for _ in range(3):
                    torch.cuda.synchronize()
                    t = time.perf_counter()
                    for _ in range(3):
                        call()
                    torch.cuda.synchronize()
                    got.append(round((time.perf_counter() - t) / 3 * 1e3, 2))
                row[f"{name}{'_sheared' if shear and name != 'shear_pass' else ''}"] = got
        rows.append(row)
        print("SHEAR_TIME", json.dumps(row), flush=True)
        del case
        torch.cuda.empty_cache()


# ---- shear_project: the relative logits computed straight into the sheared layout (no matmul output, no shear pass) --
def _rel_inputs(case, d_rel=16, seed=21):
    tokens, heads, _ = case["q"].shape
    extent = case["relative"].shape[-1]
    g = torch.Generator(device=DEVICE).manual_seed(seed)
    r = (torch.randn(tokens, heads, d_rel, generator=g, device=DEVICE) * 0.5).to(torch.bfloat16)
    proj = (torch.randn(d_rel, extent, generator=g, device=DEVICE) * 0.3).to(torch.bfloat16)
    return r, proj


def _read_columns(case, extent):
    """Per row of the sheared layout, the columns the kernel reads (distance in [0, E)), as a mask."""
    tokens, heads, _ = case["q"].shape
    mask = torch.zeros(tokens, extent + 256, dtype=torch.bool, device=DEVICE)
    starts, used = case["cu_seqlens_q"].tolist(), case["seqused_k"].tolist()
    for r in range(len(starts) - 1):
        q_len = starts[r + 1] - starts[r]
        past = used[r] - q_len
        tok = torch.arange(q_len, device=DEVICE)
        tile_end = torch.clamp((tok // 128 + 1) * 128, max=q_len)
        base = (past + tile_end + 127) // 128 * 128 - (extent + 256)
        c = torch.arange(extent + 256, device=DEVICE)
        dist = (past + tok - base)[:, None] - c[None, :]
        mask[starts[r]:starts[r + 1]] = (dist >= 0) & (dist < extent)
    return mask


@gpu
@pytest.mark.parametrize("context,queries,requests", [(16_384, 8192, 1), (82_000, 8192, 1), (5000, 700, 3), (65_573, 8, 2)])
def test_shear_project_is_the_matmul_then_the_shear(context, queries, requests, monkeypatch):
    """The fused producer against r @ rel_proj (BF16 matmul) then shear_bias, on every column the kernel reads: the same
    BF16 values but where the FP32 sums round differently (at most one BF16 step); and attention through either is
    the same within that."""
    case = _case(context, queries, seed=context + requests, requests=requests, **REAL)
    r, proj = _rel_inputs(case)
    common = {k: case[k] for k in ("cu_seqlens_q", "seqused_k")}
    fused = A.shear_project(r, proj, case["cu_seqlens_q"], case["seqused_k"], case["max_query_len"])
    unfused = A.shear_bias(r @ proj, case["cu_seqlens_q"], case["seqused_k"], case["max_query_len"])
    read = _read_columns(case, proj.shape[1])[:, None, :].expand_as(fused)
    a, b = fused[read].float(), unfused[read].float()
    # One BF16 step at the value, or at the logits' typical size where sums cancel to near zero (the two FP32 sums
    # round in another order: cuBLAS's MMA against a 16-term loop)
    scale = b.abs().mean().item()
    step = torch.maximum(b.abs(), torch.full_like(b, scale)) * 2.0 ** -7
    report = {"context": context, "queries": queries, "requests": requests, "elements": int(read.sum()),
              "differ": int((a != b).sum()), "max_abs": float((a - b).abs().max()), "typical": scale,
              "max_steps": float(((a - b).abs() / step).max())}
    print("SHEAR_PROJECT", json.dumps(report), flush=True)
    assert report["max_steps"] <= 1.0 and report["differ"] <= 0.01 * report["elements"]
    case["relative"] = r @ proj
    gate, sinks = _gated_case(case)
    monkeypatch.setenv(A.SHEAR_BIAS, "1")
    pieces = {k: case[k] for k in ("page_table", "seqused_k", "cu_seqlens_q", "max_query_len")}
    one = A.relative_attention(case["q"], case["keys"], case["values"], case["relative"], gate, sinks,
                               softmax_scale=0.1, window_left=None, **pieces)
    two = A.relative_attention(case["q"], case["keys"], case["values"], fused, gate, sinks, softmax_scale=0.1,
                               window_left=None, relative_sheared=True, **pieces)
    assert (one.float() - two.float()).abs().max().item() <= 2e-2


@gpu
def test_time_shear_project(monkeypatch):
    """Producing the bias for one 8,192-query launch: BF16 matmul then shear_bias, against shear_project. ms."""
    case = _case(16_384, 8192, seed=4, **REAL)
    r, proj = _rel_inputs(case)
    args = (case["cu_seqlens_q"], case["seqused_k"], 8192)
    calls = {"matmul_then_shear": lambda: A.shear_bias(r @ proj, *args), "shear_project": lambda: A.shear_project(r, proj, *args),
             "matmul_only": lambda: r @ proj}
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
    print("SHEAR_PROJECT_TIME", json.dumps(row), flush=True)


# ---- FAR_FA at the start of a sequence: rows with no far key, or a few --------------------------------------------
def _reference(case, softmax_scale=0.1):
    """The attention of every query row of a one-request case in FP32 on the GPU, head by head: output (T, H, D) and
    natural-log LSE (H, T)."""
    q = case["q"].float()
    tokens, heads, dim = q.shape
    extent = case["relative"].shape[-1]
    context = int(case["seqused_k"][0])
    group = heads // case["keys"].shape[2]
    keys = torch.arange(context, device=DEVICE)
    page, slot = case["page_table"][0][keys // PAGE].long(), keys % PAGE
    k_all, v_all = case["keys"][page, slot].float(), case["values"][page, slot].float()
    pos = context - tokens + torch.arange(tokens, device=DEVICE)
    dist = pos[:, None] - keys[None, :]
    out = torch.empty(tokens, heads, dim, device=DEVICE)
    lse = torch.empty(heads, tokens, device=DEVICE)
    inside = (dist >= 0) & (dist < extent)
    for h in range(heads):
        s = (q[:, h] @ k_all[:, h // group].T) * softmax_scale
        bias = torch.zeros_like(s)
        bias[inside] = case["relative"][:, h].float().gather(1, dist.clamp(0, extent - 1))[inside]
        s = torch.where(dist >= 0, s + bias, float("-inf"))
        lse[h] = torch.logsumexp(s, 1)
        out[:, h] = torch.softmax(s, 1) @ v_all[:, h // group]
    return out, lse


@gpu
@pytest.mark.parametrize("context", [8192, 16_384])
def test_far_fa_rows_at_the_start_of_a_sequence(context, monkeypatch):
    """The serving check (2026-12-04 01:5x) saw FAR_FA move logprobs at shallow positions. A first chunk (positions 0 to
    8,191: rows below 1,024 have no far key) and a second (8,192 to 16,383), every row against FP32, beside the single
    loop; FA4's raw output and LSE for the rows with no far key and with 1 to 64."""
    case = _case(context, 8192, seed=context + 5, **REAL)
    ref_out, ref_lse = _reference(case)
    got, got_lse = _merged(case, monkeypatch)
    old, old_lse = _run(case, far=False, splits=1, monkeypatch=monkeypatch)
    err = (got - ref_out).abs().amax((1, 2))
    old_err = (old - ref_out).abs().amax((1, 2))
    common = {k: case[k] for k in ("page_table", "seqused_k", "cu_seqlens_q", "max_query_len")}
    far_out, far_lse = A.far_flash(case["q"], case["keys"], case["values"], softmax_scale=0.1, extent=1024, **common)
    pos = context - 8192 + torch.arange(8192, device=DEVICE)
    n_far = (pos - 1024 + 1).clamp(min=0)
    report = {"context": context, "max_err": err.max().item(), "single_loop_max_err": old_err.max().item(),
              "worst_rows": [(int(i), int(pos[i]), int(n_far[i]), round(err[i].item(), 5), round(old_err[i].item(), 5))
                             for i in err.topk(8).indices.tolist()],
              "rows_worse_than_single_loop_x4": int((err > 4 * old_err + 1e-3).sum())}
    for name, rows in (("no_far_key", (n_far == 0).nonzero().flatten()), ("1_to_64_far_keys", ((n_far >= 1) & (n_far <= 64)).nonzero().flatten())):
        if len(rows):
            r = rows[:: max(1, len(rows) // 6)][:6].tolist()
            report[name] = {"rows": len(rows), "sample": [{"row": i, "far_keys": int(n_far[i]), "fa4_lse_head0": far_lse[i, 0].item(),
                                                            "fa4_out_absmax": far_out[i].float().abs().max().item(),
                                                            "err": round(err[i].item(), 5), "single_loop_err": round(old_err[i].item(), 5)}
                                                           for i in r],
                            "lse_finite_rows": int(torch.isfinite(far_lse[rows]).any(1).sum()),
                            "max_err": err[rows].max().item(), "single_loop_max_err": old_err[rows].max().item()}
    print("FAR_FA_START", json.dumps(report), flush=True)
    assert report["rows_worse_than_single_loop_x4"] == 0, report["worst_rows"]


def _mixed_case(lengths, contexts, seed=31):
    """A varlen batch as a serving step makes it: request i has lengths[i] query rows ending at contexts[i] keys."""
    g = torch.Generator(device=DEVICE).manual_seed(seed)
    heads, kv_heads, dim, extent = 24, 8, 128, 1024
    pages = [-(-c // PAGE) for c in contexts]
    pool = sum(pages) + 3
    perm = torch.randperm(pool, generator=g, device=DEVICE)
    width = max(pages)
    table = torch.zeros(len(contexts), width, dtype=torch.int32, device=DEVICE)
    at = 0
    for i, n in enumerate(pages):
        table[i, :n] = perm[at:at + n].int()
        at += n
    storage = (torch.randn(pool, 2, PAGE, kv_heads, dim, generator=g, device=DEVICE)).to(torch.bfloat16)
    keys, values = storage.unbind(1)
    tokens = sum(lengths)
    return dict(q=torch.randn(tokens, heads, dim, generator=g, device=DEVICE).to(torch.bfloat16), keys=keys, values=values,
                relative=(torch.randn(tokens, heads, extent, generator=g, device=DEVICE) * 0.5).to(torch.bfloat16),
                page_table=table, seqused_k=torch.tensor(contexts, dtype=torch.int32, device=DEVICE),
                cu_seqlens_q=torch.tensor([0] + list(__import__("itertools").accumulate(lengths)), dtype=torch.int32,
                                          device=DEVICE),
                max_query_len=max(lengths))


@gpu
def test_far_fa_in_a_mixed_serving_batch(monkeypatch):
    """A serving step's varlen batch: a new prompt's first chunk (positions 0-8,191), one decode row at 50k, eight
    verify rows at 20k, and a short prompt's rows at 700-999 (no far key). Every row against FP32 per request."""
    lengths, contexts = [8192, 1, 8, 300], [8192, 50_000, 20_000, 1000]
    case = _mixed_case(lengths, contexts)
    got, got_lse = _merged(case, monkeypatch)
    old, _ = _run(case, far=False, splits=1, monkeypatch=monkeypatch)
    common = {k: case[k] for k in ("page_table", "seqused_k", "cu_seqlens_q", "max_query_len")}
    _, far_lse = A.far_flash(case["q"], case["keys"], case["values"], softmax_scale=0.1, extent=1024, **common)
    starts = case["cu_seqlens_q"].tolist()
    report, worst = {}, 0
    for r in range(len(lengths)):
        sub = {"q": case["q"][starts[r]:starts[r + 1]], "keys": case["keys"], "values": case["values"],
               "relative": case["relative"][starts[r]:starts[r + 1]], "page_table": case["page_table"][r:r + 1],
               "seqused_k": case["seqused_k"][r:r + 1]}
        ref, _ = _reference(sub)
        err = (got[starts[r]:starts[r + 1]] - ref).abs().amax((1, 2))
        old_err = (old[starts[r]:starts[r + 1]] - ref).abs().amax((1, 2))
        pos = contexts[r] - lengths[r] + torch.arange(lengths[r], device=DEVICE)
        empty = pos < 1024
        report[f"request{r}"] = {"rows": lengths[r], "max_err": err.max().item(), "single_loop_max_err": old_err.max().item(),
                                 "worse_x4": int((err > 4 * old_err + 1e-3).sum()),
                                 "no_far_rows": int(empty.sum()),
                                 "fa4_lse_finite_on_no_far_rows": int(torch.isfinite(far_lse[starts[r]:starts[r + 1]][empty]).any(1).sum())}
        worst += report[f"request{r}"]["worse_x4"]
    print("FAR_FA_MIXED", json.dumps(report), flush=True)
    assert worst == 0, report


@gpu
@pytest.mark.parametrize("far_fa", [False, True])
def test_far_fa_replayed_from_a_cuda_graph(far_fa, monkeypatch):
    """The engine replays prompt-reading steps from CUDA graphs (prefill_cuda_graph): FAR_FA captured with one batch
    composition and replayed with another of the same shape (same token count and request capacity; other lengths
    and depths, a first chunk among them) gives what an eager call gives."""
    monkeypatch.setenv(A.FAR_FA, "1" if far_fa else "0")
    monkeypatch.setenv(A.FAR_LOOP, "0")
    capture = _mixed_case([4096, 4096, 1, 8], [50_000, 4096, 20_000, 30_000], seed=41)
    replay = _mixed_case([8192, 1, 1, 7], [8192, 60_000, 40_000, 2000], seed=42)  # the same 8,201 rows
    gate, sinks = _gated_case(capture)
    width = max(capture["page_table"].shape[1], replay["page_table"].shape[1])
    statics = {k: capture[k].clone() for k in ("q", "relative", "seqused_k", "cu_seqlens_q")}
    statics["page_table"] = torch.zeros(4, width, dtype=torch.int32, device=DEVICE)
    statics["page_table"][:, :capture["page_table"].shape[1]] = capture["page_table"]
    pool_k = torch.cat([capture["keys"], replay["keys"]])
    pool_v = torch.cat([capture["values"], replay["values"]])
    shift = capture["keys"].shape[0]

    def call():
        return A.relative_attention(statics["q"], pool_k, pool_v, statics["relative"], gate, sinks,
                                    page_table=statics["page_table"], seqused_k=statics["seqused_k"],
                                    cu_seqlens_q=statics["cu_seqlens_q"], max_query_len=8192, softmax_scale=0.1,
                                    window_left=None)
    for _ in range(2):  # compile and warm outside the capture, as the engine does
        call()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = call()
    for k in ("q", "relative", "seqused_k", "cu_seqlens_q"):
        statics[k].copy_(replay[k])
    statics["page_table"].zero_()
    statics["page_table"][:, :replay["page_table"].shape[1]] = replay["page_table"] + shift
    graph.replay()
    torch.cuda.synchronize()
    eager = call()
    diff = (out.float() - eager.float()).abs()
    print("GRAPH_REPLAY", json.dumps({"far_fa": far_fa, "max": diff.max().item(),
                                      "rows_off": int((diff.amax((1, 2)) > 1e-6).sum())}), flush=True)
    assert diff.max().item() == 0.0


@gpu
def test_far_fa_packed_query_heads(monkeypatch):
    """RESIN_INKLING_FAR_FA_PACK: FA4's far part with pack_gqa for Inkling's 3 query heads per KV head: the same
    attention (rounding only) and its time against the unpacked call, 8,192 queries at three depths."""
    rows = []
    for context in (16_384, 82_000, 315_000):
        case = _case(context, 8192, seed=context + 9, **REAL)
        common = {k: case[k] for k in ("page_table", "seqused_k", "cu_seqlens_q", "max_query_len")}
        res = {"context": context}
        outs = {}
        for pack in ("0", "1"):
            monkeypatch.setenv(A.FAR_FA_PACK, pack)
            try:
                call = lambda: A.far_flash(case["q"], case["keys"], case["values"], softmax_scale=0.1, extent=1024,  # noqa: E731
                                           **common)
                outs[pack] = call()
                got = []
                for _ in range(3):
                    torch.cuda.synchronize()
                    t = time.perf_counter()
                    for _ in range(3):
                        call()
                    torch.cuda.synchronize()
                    got.append(round((time.perf_counter() - t) / 3 * 1e3, 2))
                res[f"pack{pack}_ms"] = got
            except Exception as e:  # noqa: BLE001 - FA4 may not pack a group of 3: say so
                res[f"pack{pack}_error"] = f"{type(e).__name__}: {e}"[:300]
        if "0" in outs and "1" in outs:
            res["out_apart"] = (outs["0"][0].float() - outs["1"][0].float()).abs().max().item()
            a, b = outs["0"][1], outs["1"][1]
            fin = torch.isfinite(a) & torch.isfinite(b)
            res["lse_apart"] = (a[fin] - b[fin]).abs().max().item()
        rows.append(res)
        print("FAR_FA_PACK", json.dumps(res), flush=True)
        del case
        torch.cuda.empty_cache()
    for r in rows:
        if "out_apart" in r:
            assert r["out_apart"] <= 1.6e-2 and r["lse_apart"] <= 1e-3, r
