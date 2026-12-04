"""Lane M op tests on 1x H200: each fused decode-glue kernel against (a) an FP64 implementation of the checkpoint's
inference/model.py math and (b) the torch/TileLang chain it replaces. Records go to $ARC_OPTEST_REPORT.

Tolerances come from the arithmetic: BF16 outputs by relative L2 (one BF16 rounding is <= 2^-9 relative), FP32 mixes
by max abs error; the fused path must also be no further from FP64 than the chain it replaces.
"""

from __future__ import annotations

import json
import os
import time

import pytest
import torch

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 9,
    reason="lane M kernels target sm90",
)
DEVICE = torch.device("cuda", 0)
DIM, HC, NMIX = 5120, 4, 24
NORM_EPS, HC_EPS, ITERS = 1e-20, 1e-6, 20


def record(name, **metrics):
    row = {"test": name, "gpu": torch.cuda.get_device_name(0), **metrics}
    path = os.environ.get("ARC_OPTEST_REPORT")
    if path:
        with open(path, "a") as handle:
            handle.write(json.dumps(row, default=float) + "\n")
    print(json.dumps(row, default=float))


def rel_l2(actual, expected):
    actual, expected = actual.double(), expected.double()
    return float((actual - expected).norm() / expected.norm().clamp_min(1e-30))


def max_abs(actual, expected):
    return float((actual.double() - expected.double()).abs().max())


def hc_inputs(rows, seed=0):
    g = torch.Generator(device=DEVICE).manual_seed(seed)
    def n(*shape, scale=1.0):
        return torch.randn(*shape, generator=g, device=DEVICE) * scale
    residual = (n(rows, HC, DIM) * torch.tensor([1.0, 0.5, 2.0, 0.8], device=DEVICE)[:, None]).bfloat16()
    output = n(rows, DIM, scale=0.7).bfloat16()
    post = 2 * torch.sigmoid(n(rows, HC))
    comb = torch.softmax(n(rows, HC, HC), -1)
    pre = torch.sigmoid(n(rows, HC)) + HC_EPS
    fn = n(NMIX, HC * DIM, scale=0.02)
    scale = torch.tensor([0.9, 1.1, 0.7], device=DEVICE)
    base = n(NMIX, scale=0.5)
    weight = (1 + n(DIM, scale=0.1)).bfloat16()
    return output, residual, post, comb, pre, fn, scale, base, weight


def sinkhorn64(mixes, scale, base):
    mixes, scale, base = mixes.double(), scale.double(), base.double()
    pre = torch.sigmoid(mixes[..., :HC] * scale[0] + base[:HC]) + HC_EPS
    post = 2 * torch.sigmoid(mixes[..., HC:2 * HC] * scale[1] + base[HC:2 * HC])
    comb = (mixes[..., 2 * HC:] * scale[2] + base[2 * HC:]).unflatten(-1, (HC, HC))
    comb = comb.softmax(-1) + HC_EPS
    comb = comb / (comb.sum(-2, keepdim=True) + HC_EPS)
    for _ in range(ITERS - 1):
        comb = comb / (comb.sum(-1, keepdim=True) + HC_EPS)
        comb = comb / (comb.sum(-2, keepdim=True) + HC_EPS)
    return pre, post, comb


def reference64(output, residual, post, comb, pre, fn, scale, base, weight):
    """inference/model.py hc_post -> hc_mixes -> hc_pre -> RMSNorm, in FP64 with the model's BF16 roundings."""
    if output is not None:
        new_res = (post.double()[..., None] * output.double()[..., None, :]
                   + (comb.double()[..., None] * residual.double()[..., None, :]).sum(-3)).bfloat16()
    else:
        new_res = residual
    x = new_res.double().flatten(-2)
    mixes = (x @ fn.double().T) * torch.rsqrt(x.square().mean(-1, keepdim=True) + NORM_EPS)
    p, q, c = sinkhorn64(mixes, scale, base)
    collapsed = (pre.double()[..., None] * new_res.double()).sum(-2).bfloat16().double()
    value = (weight.double() * collapsed * torch.rsqrt(collapsed.square().mean(-1, keepdim=True) + NORM_EPS))
    return value.bfloat16(), new_res, p, q, c


_NORMS = {}


def _norm(weight):
    """One module per process (built outside graph capture); the weight is a device-to-device copy each call."""
    from resin.backend.layers import RMSNorm

    if "norm" not in _NORMS:
        _NORMS["norm"] = RMSNorm(DIM, NORM_EPS).to(DEVICE)
    _NORMS["norm"].weight.data.copy_(weight)
    return _NORMS["norm"]


def current_chain(output, residual, post, comb, pre, fn, scale, base, weight):
    """The stage-1 sm90 path (Block.forward non-lazy): torch expand, TF32 prenorm, TileLang Sinkhorn, collapse,
    Quack RMSNorm."""
    from resin_models_cuda.deepseek_v41.hc import prenorm
    from resin_models_cuda.deepseek_v41.kernels import hc_split_sinkhorn
    from resin_models_cuda.deepseek_v41.model import Block

    norm = _norm(weight)
    new_res = Block.expand(output[None], residual[None], post[None], comb[None]) if output is not None else residual[None]
    mixes = prenorm(new_res, fn, NORM_EPS)
    p, q, c = hc_split_sinkhorn(mixes, scale, base, HC, ITERS, HC_EPS)
    value = norm(Block.collapse(new_res, pre[None]))
    return value[0], new_res[0], p[0], q[0], c[0]


@pytest.mark.parametrize("rows", [1, 4, 6, 24, 37, 128])
@pytest.mark.parametrize("fresh", [False, True])
def test_hc_transition(rows, fresh):
    from resin_models_cuda.deepseek_v41.lane_m import hc_transition

    output, residual, post, comb, pre, fn, scale, base, weight = hc_inputs(rows, seed=rows)
    if fresh:
        output = None
    ours = hc_transition(output, residual, post, comb, pre, fn, scale, base, weight, norm_eps=NORM_EPS,
                         hc_eps=HC_EPS, iters=ITERS)
    ref = reference64(output, residual, post, comb, pre, fn, scale, base, weight)
    cur = current_chain(output, residual, post, comb, pre, fn, scale, base, weight)
    names = ("value", "residual", "pre", "post", "comb")
    err = {f"ours_{k}": (rel_l2 if i < 2 else max_abs)(ours[i], ref[i]) for i, k in enumerate(names)}
    err.update({f"chain_{k}": (rel_l2 if i < 2 else max_abs)(cur[i], ref[i]) for i, k in enumerate(names)})
    # Expand rounds to BF16; a value within an ulp of a rounding boundary can land on either neighbour (FP32 FMA vs
    # FP64), and the mixes see that flip. Isolate the downstream arithmetic: FP64 from OUR rounded residual.
    iso = reference64(None, ours[1], post, comb, pre, fn, scale, base, weight)
    err.update({f"iso_{k}": (rel_l2 if i < 2 else max_abs)(ours[i], iso[i]) for i, k in enumerate(names) if i != 1})
    # BF16 ulps between our residual and FP64's (bit patterns are monotone within a sign).
    a_bits, b_bits = ours[1].view(torch.int16).int(), ref[1].view(torch.int16).int()
    same_sign = (a_bits < 0) == (b_bits < 0)
    ulps = torch.where(same_sign, (a_bits - b_bits).abs(), (a_bits & 0x7FFF) + (b_bits & 0x7FFF))
    err["residual_max_ulp"] = int(ulps.max())
    err["residual_ulp_mismatch"] = int((ulps > 0).sum())
    # Fidelity gate reporting: per-op max / mean abs error of the fused path against the current (stage-1) path.
    for i, k in enumerate(names):
        d = (ours[i].double() - cur[i].double()).abs()
        err[f"vs_current_{k}_max"] = float(d.max())
        err[f"vs_current_{k}_mean"] = float(d.mean())
    err["accumulation"] = "FP32 (expand, prenorm dot + sum of squares, Sinkhorn, collapse, RMSNorm)"
    record("hc_transition", rows=rows, fresh=fresh, **err)
    assert err["ours_value"] < 4e-3 and err["ours_residual"] < 2e-3
    if output is not None:
        # Cancellation-aware bound for the expand: one BF16 rounding of the result plus FP32 error on the sum of
        # term magnitudes (5 products, 5 adds).
        terms = (post.double().abs()[..., None] * output.double().abs()[..., None, :]
                 + (comb.double().abs()[..., None] * residual.double().abs()[..., None, :]).sum(-3))
        # One BF16 ulp is up to 2^-7 |x| (bottom of a binade); double rounding can cost a full ulp.
        bound = 2.0 ** -7 * ref[1].double().abs() + 16 * 2.0 ** -24 * terms
        excess = ((ours[1].double() - ref[1].double()).abs() - bound).max()
        err["residual_bound_excess"] = float(excess)
        record("hc_transition_residual_bound", rows=rows, excess=float(excess))
        assert float(excess) <= 0.0
    for k in ("pre", "post", "comb"):
        assert err[f"iso_{k}"] < 5e-6, k
        assert err[f"ours_{k}"] <= max(err[f"chain_{k}"], 1e-6) * 1.01, k


def _graph(fn):
    torch.cuda.synchronize()
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(2):
            fn()
    torch.cuda.current_stream().wait_stream(s)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = fn()
    return graph, out


def _time(graph, n=200):
    for _ in range(5):
        graph.replay()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(n):
        graph.replay()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) / n * 1e3


@pytest.mark.parametrize("rows", [4, 24, 128])
def test_hc_transition_graph_pdl_timing(rows):
    """Two chained transitions (attn then ffn) in one CUDA graph: fused (PDL off/on) vs the stage-1 chain.
    Graph replay must equal eager bit-for-bit; PDL must not change results."""
    from resin_models_cuda.deepseek_v41 import lane_m as M

    output, residual, post, comb, pre, fn, scale, base, weight = hc_inputs(rows, seed=7)
    fn2 = fn.flip(0).contiguous()

    def fused():
        v, r, p, q, c = M.hc_transition(output, residual, post, comb, pre, fn, scale, base, weight,
                                        norm_eps=NORM_EPS, hc_eps=HC_EPS, iters=ITERS)
        return M.hc_transition(v, r, q, c, p, fn2, scale, base, weight, norm_eps=NORM_EPS, hc_eps=HC_EPS,
                               iters=ITERS)

    def chain():
        v, r, p, q, c = current_chain(output, residual, post, comb, pre, fn, scale, base, weight)
        return current_chain(v, r, q, c, p, fn2, scale, base, weight)

    eager = fused()
    times = {}
    for pdl in (False, True):
        M.PDL_OVERRIDE = pdl
        graph, out = _graph(fused)
        graph.replay()
        torch.cuda.synchronize()
        for a, b in zip(out, eager):
            assert torch.equal(a, b), f"graph replay (pdl={pdl}) differs from eager"
        times[f"fused_pdl{int(pdl)}_us"] = _time(graph)
    M.PDL_OVERRIDE = None
    graph, _ = _graph(chain)
    times["chain_us"] = _time(graph)
    record("hc_transition_pair_graph", rows=rows, has_gdc=M._HAS_GDC, **times)


@pytest.mark.parametrize("rows", [1, 4, 24, 128])
@pytest.mark.parametrize("experts,topk", [(384, 6), (128, 3)])
def test_fused_gate(rows, experts, topk):
    """Router kernels (Gate.forward -> router.route) vs the stage-1 torch Gate (FP32 linear on upcast BF16) and an
    FP64 reference."""
    from types import SimpleNamespace

    from resin_models_cuda.deepseek_v41 import lane_m as M
    from resin_models_cuda.deepseek_v41.model import Gate

    g = torch.Generator(device=DEVICE).manual_seed(rows * 1000 + experts)
    hidden = torch.randn(rows, DIM, generator=g, device=DEVICE).bfloat16()
    args = SimpleNamespace(n_activated_experts=topk, dim=DIM, n_routed_experts=experts, vision_n_layers=0,
                           image_token_id=0, gate_temp=1.0, route_scale=1.5, norm_topk_prob=True,
                           score_func="sqrtsoftplus")
    gate = Gate(args).to(DEVICE)
    with torch.no_grad():
        gate.weight.data = (torch.randn(experts, DIM, generator=g, device=DEVICE) * 0.02).bfloat16()
        gate.bias.data = torch.randn(experts, generator=g, device=DEVICE) * 0.05
    w_ref, i_ref = gate(hidden, None)
    gate.fused = True
    w_ours, i_ours = gate(hidden, None)
    logits = hidden.double() @ gate.weight.double().T
    scores = torch.nn.functional.softplus(logits).sqrt()
    i64 = (scores + gate.bias.double()).topk(topk, dim=-1).indices
    w64 = scores.gather(-1, i64)
    w64 = w64 / (w64.sum(-1, keepdim=True) + 1e-20) * 1.5
    same_ref = bool(torch.equal(i_ours.long(), i_ref.long()))
    same_64 = bool(torch.equal(i_ours.long(), i64))
    record("fused_gate", rows=rows, experts=experts, topk=topk, indices_equal_torch=same_ref,
           indices_equal_fp64=same_64, w_maxabs_vs_fp64=max_abs(w_ours, w64),
           torch_w_maxabs_vs_fp64=max_abs(w_ref, w64), vs_current_w_max=max_abs(w_ours, w_ref),
           vs_current_w_mean=float((w_ours.double() - w_ref.double()).abs().mean()),
           accumulation="FP32 IEEE (no tensor cores), one chunk order for every row count")
    assert same_64 and same_ref
    assert i_ours.dtype == torch.int32 and w_ours.dtype == torch.float32 and w_ours.is_contiguous()
    assert max_abs(w_ours, w64) < 2e-6

    # Graph capture with PDL on: identical to eager.
    M.PDL_OVERRIDE = True
    graph, out = _graph(lambda: gate(hidden, None))
    graph.replay()
    torch.cuda.synchronize()
    M.PDL_OVERRIDE = None
    assert torch.equal(out[0], w_ours) and torch.equal(out[1], i_ours)
    gate.fused = False
    t_ref = _time(_graph(lambda: gate(hidden, None))[0])
    gate.fused = True
    t_ours = _time(_graph(lambda: gate(hidden, None))[0])
    record("fused_gate_graph_time", rows=rows, experts=experts, torch_us=t_ref, fused_us=t_ours)


@pytest.mark.parametrize("rows", [1, 4, 24, 130])
def test_moe_prep_bit_exact(rows):
    """clone + TileLang act_quant(inplace) + id remap (stage-1 w4a16_moe prologue) vs one fused launch."""
    from resin_models_cuda.deepseek_v41.kernels import act_quant
    from resin_models_cuda.deepseek_v41.lane_m import moe_prep

    g = torch.Generator(device=DEVICE).manual_seed(rows)
    hidden = (torch.randn(rows, DIM, generator=g, device=DEVICE) * torch.logspace(-6, 2, DIM, device=DEVICE)).bfloat16()
    hidden[:, :64] = 0  # amax clamp path
    indices = torch.randint(0, 384, (rows, 6), generator=g, device=DEVICE).int()
    weights = torch.rand(rows, 6, generator=g, device=DEVICE)
    start, local = 96, 96
    ref = hidden.clone()
    act_quant(ref, 32, "ue8m0", torch.float8_e8m0fnu, inplace=True)
    ids = indices.int() - start
    owned = (ids >= 0) & (ids < local)
    ref_ids = torch.where(owned, ids, local).int()
    ref_w = weights.float().masked_fill(~owned, 0)
    x, lid, lw = moe_prep(hidden, indices, weights, start=start, local=local)
    same = (torch.equal(x, ref), torch.equal(lid, ref_ids), torch.equal(lw, ref_w))
    record("moe_prep", rows=rows, x_equal=same[0], ids_equal=same[1], weights_equal=same[2],
           x_mismatch=int((x != ref).sum()))
    assert all(same)


@pytest.mark.parametrize("rows", [1, 4, 24])
def test_swiglu(rows):
    from resin_models_cuda.deepseek_v41.lane_m import swiglu

    g = torch.Generator(device=DEVICE).manual_seed(rows)
    gate_up = (torch.randn(rows, 2 * 2304, generator=g, device=DEVICE) * 4).bfloat16()
    gate, up = gate_up[:, :2304].float(), gate_up[:, 2304:].float()
    gate, up = gate.clamp(max=10.0), up.clamp(-10.0, 10.0)
    ref = (torch.nn.functional.silu(gate) * up).bfloat16()
    ours = swiglu(gate_up, 10.0)
    diff = (ours.float() - ref.float()).abs() / ref.float().abs().clamp_min(1e-30)
    record("swiglu", rows=rows, equal=bool(torch.equal(ours, ref)), mismatch=int((ours != ref).sum()),
           max_rel=float(diff.max()))
    assert float(diff.max()) <= 2.0 ** -7


@pytest.mark.parametrize("rows", [1, 4, 24])
def test_rope_bit_exact(rows):
    from resin_models_cuda.deepseek_v41.hopper import rope_tail
    from resin_models_cuda.deepseek_v41.lane_m import rope_inverse_, rope_query

    g = torch.Generator(device=DEVICE).manual_seed(rows)
    heads, dim = 64, 512
    merged = torch.randn(rows, heads * dim + 4096, generator=g, device=DEVICE).bfloat16()  # Q-B + index Q-B
    query = merged[:, : heads * dim]
    angles = torch.rand(32768, 32, generator=g, device=DEVICE) * 6.28
    cos_sin = torch.cat((angles.cos(), angles.sin()), -1).contiguous()
    positions = torch.randint(0, 32768, (rows,), generator=g, device=DEVICE)
    ref = query.reshape(-1, heads, dim).clone()
    rope_tail(ref, positions, cos_sin)
    ours = rope_query(query, positions, cos_sin, heads, dim)
    # The draft and model.Attention paths pass [batch, tokens, heads, dim] views of the merged projection.
    ours4d = rope_query(query.unflatten(-1, (heads, dim))[None], positions, cos_sin, heads, dim)
    assert torch.equal(ours4d, ours)
    out = torch.randn(rows, heads, dim, generator=g, device=DEVICE).bfloat16()
    ref_inv = out.clone()
    rope_tail(ref_inv, positions, cos_sin, inverse=True)
    ours_inv = rope_inverse_(out.clone(), positions, cos_sin)
    record("rope", rows=rows, query_equal=bool(torch.equal(ours, ref)), inverse_equal=bool(torch.equal(ours_inv, ref_inv)),
           query_mismatch=int((ours != ref).sum()), inverse_mismatch=int((ours_inv != ref_inv).sum()))
    assert torch.equal(ours, ref) and torch.equal(ours_inv, ref_inv)


@pytest.mark.parametrize("rows,width,extra", [(1, 128, 512), (4, 128, 512), (24, 128, 0), (6, 128, 4)])
def test_sparse_index(rows, width, extra):
    from resin_models_cuda.deepseek_v41.lane_m import sparse_index

    g = torch.Generator(device=DEVICE).manual_seed(rows + width + extra)
    window = torch.randint(-1, 1000, (rows, width), generator=g, device=DEVICE)
    ext = torch.randint(-1, 1000, (rows, extra), generator=g, device=DEVICE).int() if extra else None
    base = torch.arange(rows, device=DEVICE, dtype=torch.int32)[:, None] * width
    ref = torch.where(window.int() >= 0, base + torch.arange(width, device=DEVICE, dtype=torch.int32), -1)
    if ext is not None:
        base = rows * width + torch.arange(rows, device=DEVICE, dtype=torch.int32)[:, None] * extra
        ref = torch.cat((ref, torch.where(ext >= 0, base + torch.arange(extra, device=DEVICE, dtype=torch.int32), -1)), -1)
    pad = -ref.shape[-1] % 128
    ref = torch.nn.functional.pad(ref, (0, pad), value=-1)
    ours = sparse_index(window, ext)
    record("sparse_index", rows=rows, width=width, extra=extra, equal=bool(torch.equal(ours, ref)))
    assert torch.equal(ours, ref)


def _cold_time(fn, n=50):
    """Graph replay time of fn() with L2 flushed first (a 256 MB memset), minus the flush alone."""
    flush = torch.empty(256 << 20, dtype=torch.uint8, device=DEVICE)
    g_flush, _ = _graph(lambda: flush.zero_())
    g_both, _ = _graph(lambda: (flush.zero_(), fn()))
    return _time(g_both, n) - _time(g_flush, n)


@pytest.mark.parametrize("rows", [3, 4, 24])
def test_cold_l2_timing(rows):
    """Decode reality: weights are evicted between layers. Time the fused router and HC transition with a cold L2."""
    from types import SimpleNamespace

    from resin_models_cuda.deepseek_v41 import lane_m as M
    from resin_models_cuda.deepseek_v41.model import Gate

    g = torch.Generator(device=DEVICE).manual_seed(rows)
    hidden = torch.randn(rows, DIM, generator=g, device=DEVICE).bfloat16()
    args = SimpleNamespace(n_activated_experts=6, dim=DIM, n_routed_experts=384, vision_n_layers=0, image_token_id=0,
                           gate_temp=1.0, route_scale=1.5, norm_topk_prob=True, score_func="sqrtsoftplus")
    gate = Gate(args).to(DEVICE)
    with torch.no_grad():
        gate.weight.data = (torch.randn(384, DIM, generator=g, device=DEVICE) * 0.02).bfloat16()
    times = {}
    gate.fused = False
    times["gate_torch_cold_us"] = _cold_time(lambda: gate(hidden, None))
    gate.fused = True
    times["gate_fused_cold_us"] = _cold_time(lambda: gate(hidden, None))
    output, residual, post, comb, pre, fn, scale, base, weight = hc_inputs(rows, seed=3)
    times["hc_fused_cold_us"] = _cold_time(lambda: M.hc_transition(
        output, residual, post, comb, pre, fn, scale, base, weight, norm_eps=NORM_EPS, hc_eps=HC_EPS, iters=ITERS))
    times["hc_chain_cold_us"] = _cold_time(lambda: current_chain(output, residual, post, comb, pre, fn, scale, base,
                                                                 weight))
    record("cold_l2_timing", rows=rows, **times)


def test_gate_concurrent_with_shared_expert():
    """In the decode graph the router runs concurrently with the shared expert's two block-32 FP8 GEMMs (side
    stream). Time router alone, GEMMs alone, and both forked in one graph."""
    from types import SimpleNamespace

    from resin_models_cuda.deepseek_v41.hopper import fp8_block32_linear
    from resin_models_cuda.deepseek_v41.model import Gate

    g = torch.Generator(device=DEVICE).manual_seed(11)
    rows = 4
    hidden = torch.randn(rows, DIM, generator=g, device=DEVICE).bfloat16()
    args = SimpleNamespace(n_activated_experts=6, dim=DIM, n_routed_experts=384, vision_n_layers=0, image_token_id=0,
                           gate_temp=1.0, route_scale=1.5, norm_topk_prob=True, score_func="sqrtsoftplus")
    gate = Gate(args).to(DEVICE)
    with torch.no_grad():
        gate.weight.data = (torch.randn(384, DIM, generator=g, device=DEVICE) * 0.02).bfloat16()
    gate.fused = True
    w1 = torch.randn(4608, DIM, generator=g, device=DEVICE).clamp(-4, 4).to(torch.float8_e4m3fn)
    s1 = torch.full((4608 // 32, DIM // 32), 2.0 ** -8, device=DEVICE).to(torch.float8_e8m0fnu)
    side = torch.cuda.Stream()

    def shared():
        return fp8_block32_linear(hidden, w1, s1)

    def both():
        main = torch.cuda.current_stream()
        side.wait_stream(main)
        with torch.cuda.stream(side):
            y = shared()
        out = gate(hidden, None)
        main.wait_stream(side)
        return out, y

    times = {"shared_alone_us": _time(_graph(shared)[0]),
             "gate_alone_us": _time(_graph(lambda: gate(hidden, None))[0]),
             "gate_with_shared_us": _time(_graph(both)[0])}
    record("gate_concurrency", rows=rows, **times)


@pytest.mark.parametrize("rows", [1, 4, 8])
def test_markov_step(rows):
    """DSpark Markov position: fused head GEMV + add + argmax vs embedding + FP32 linear + add + torch.argmax."""
    from resin_models_cuda.deepseek_v41.lane_m_draft import markov_step

    g = torch.Generator(device=DEVICE).manual_seed(rows)
    vocab, rank = 129280, 256
    emb = (torch.randn(vocab, rank, generator=g, device=DEVICE) * 0.05).bfloat16()
    head = (torch.randn(vocab, rank, generator=g, device=DEVICE) * 0.05).bfloat16()
    logits = torch.randn(rows, 3, vocab, generator=g, device=DEVICE)
    prev = torch.randint(0, vocab, (rows,), generator=g, device=DEVICE)
    bias = torch.nn.functional.linear(torch.nn.functional.embedding(prev, emb).float(), head.float())
    ref = (logits[:, 1] + bias).argmax(-1)
    ours = markov_step(logits[:, 1], emb, head, prev)
    t_ref = _time(_graph(lambda: (logits[:, 1] + torch.nn.functional.linear(
        torch.nn.functional.embedding(prev, emb), head).float()).argmax(-1))[0])
    t_ours = _time(_graph(lambda: markov_step(logits[:, 1], emb, head, prev))[0])
    record("markov_step", rows=rows, equal=bool(torch.equal(ours, ref)), torch_us=t_ref, fused_us=t_ours,
           accumulation="FP32 FMA over the 256-wide rank, fixed order")
    assert torch.equal(ours, ref)


@pytest.mark.parametrize("rows", [1, 6, 24, 37, 96, 192])
@pytest.mark.parametrize("fresh", [False, True])
def test_hc_transition_tf32(rows, fresh, monkeypatch):
    """RESIN_M_HC_TF32 (lane v2, 2026-12-04): kernel A tiled at every row count with the prenorm mixes product on TF32
    tensor cores, as vLLM's tf32_hc_prenorm_gemm computes it. The value and residual keep the FP32 path's bounds. pre,
    post and comb carry TF32's error through Sinkhorn: a 10-bit mantissa on a 20,480-term product (measured 2e-4 to
    1.5e-3 absolute on post, which lies in (0, 2)); the bound is 4e-3 absolute, the quality gate decides the rest."""
    from resin_models_cuda.deepseek_v41 import lane_m as M

    monkeypatch.setenv("RESIN_M_HC_TF32", "1")
    output, residual, post, comb, pre, fn, scale, base, weight = hc_inputs(rows, seed=rows + 1)
    if fresh:
        output = None
    ours = M.hc_transition(output, residual, post, comb, pre, fn, scale, base, weight, norm_eps=NORM_EPS,
                           hc_eps=HC_EPS, iters=ITERS)
    ref = reference64(output, residual, post, comb, pre, fn, scale, base, weight)
    cur = current_chain(output, residual, post, comb, pre, fn, scale, base, weight)
    names = ("value", "residual", "pre", "post", "comb")
    err = {f"ours_{k}": (rel_l2 if i < 2 else max_abs)(ours[i], ref[i]) for i, k in enumerate(names)}
    err.update({f"chain_{k}": (rel_l2 if i < 2 else max_abs)(cur[i], ref[i]) for i, k in enumerate(names)})
    record("hc_transition_tf32", rows=rows, fresh=fresh, **err)
    assert err["ours_value"] < 4e-3 and err["ours_residual"] < 2e-3
    for k in ("pre", "post", "comb"):
        assert err[f"ours_{k}"] < 4e-3, k
