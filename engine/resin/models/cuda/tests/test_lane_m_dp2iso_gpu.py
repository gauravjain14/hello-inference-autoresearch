"""Lane M DP2 isolation (branch lane-m-dp2iso, evidence only): is a fixed row's output bit-invariant to the other rows
in the call, and run-to-run deterministic? One record per case to $ARC_OPTEST_REPORT; the tests only fail on errors,
the records are the result.

The question comes from mixed2 run 20261202-142358-mx2 (step 15, rank 1): two decode rows (8 verify rows) ran eagerly
in a coordinated MIXED step and, in the reference, inside the DP decode graph at the common bucket of 3 decoders (12
rows, 4 of them padding: resin/backend/cuda/runner.py, required = max over ranks). Ops tested at those shapes:

(a) W4A16 routed MoE (hopper.w4a16_moe, FlashInfer SM90 CUTLASS), laid out as the EP receive buffer [2 x capacity]
    (inactive slots: zero hidden, id = num_experts, weight 0), capacities 4..4096 (decode graph 12, mixed consumer
    bucket 64, producer bucket 2,080), other rows spread or concentrated on the probe rows' experts.
(b) vLLM Humming MoE port (gate/batch4 vllm_moe.VllmHummingExperts), deterministic and stream-K, same layouts
    (skipped without humming / the port).
(c) Routers: the decode router (router.route, which replaced lane_m.fused_gate) at 1..64 rows; the token-aware FP32
    router (Gate's torch path) for the same tokens at different M.
(d) Attention: K1 sparse MLA decode (hopper.native_sparse_attention -> sm90/k1_sparse_mla) at 4..32 rows with 128
    window + 512 C1 keys, including the graph layout (padding rows without keys) and a CUDA-graph capture; DeepSelect
    top-k at logits widths 16,384 (eager capacity) vs 65,536 (graph capacity); the FP4 index logits kernel at 8 vs 12
    rows and both widths.
"""

from __future__ import annotations

import json
import os

import pytest
import torch

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 9,
    reason="sm90 op tests",
)
DEVICE = torch.device("cuda", 0)
DIM, INTER, EXPERTS, LOCAL, TOPK = 5120, 2304, 384, 192, 6  # DeepSeek-V4.1-Flash routed experts, EP2 rank 0
PROBE = 8  # rank 1's decode rows in step 15: 2 decoders x (K + 1)
REPEATS = 10


def record(name, **metrics):
    row = {"test": name, "gpu": torch.cuda.get_device_name(0), **metrics}
    path = os.environ.get("ARC_OPTEST_REPORT")
    if path:
        with open(path, "a") as handle:
            handle.write(json.dumps(row, default=float) + "\n")
    print(json.dumps(row, default=float))


def diff(a, b):
    """(bit-equal, differing elements, max |a - b|) of two tensors of the same shape."""
    a, b = a.float(), b.float()
    same = (a == b) | (torch.isnan(a) & torch.isnan(b))
    return bool(same.all()), int((~same).sum()), float((a - b).abs().nan_to_num(0).max()) if a.numel() else 0.0


# ------------------------------------------------------------------------------------------------- (a) W4A16 MoE


@pytest.fixture(scope="module")
def w4a16():
    from resin_models_cuda.deepseek_v41.hopper import prepare_w4a16_experts

    g = torch.Generator(device=DEVICE).manual_seed(7)
    w13 = torch.randint(0, 256, (LOCAL, 2 * INTER, DIM // 2), device=DEVICE, dtype=torch.uint8, generator=g)
    w2 = torch.randint(0, 256, (LOCAL, DIM, INTER // 2), device=DEVICE, dtype=torch.uint8, generator=g)
    s13 = torch.randint(118, 123, (LOCAL, 2 * INTER, DIM // 32), device=DEVICE, dtype=torch.uint8, generator=g)
    s2 = torch.randint(118, 123, (LOCAL, DIM, INTER // 32), device=DEVICE, dtype=torch.uint8, generator=g)
    checkpoint = tuple(t.clone() for t in (w13, s13, w2, s2))
    packed = prepare_w4a16_experts(w13.view(torch.float4_e2m1fn_x2), s13.view(torch.float8_e8m0fnu),
                                   w2.view(torch.float4_e2m1fn_x2), s2.view(torch.float8_e8m0fnu))
    extra = (torch.ones(LOCAL, device=DEVICE), torch.zeros(LOCAL, device=DEVICE),
             torch.full((LOCAL,), 10.0, device=DEVICE))
    return packed, extra, checkpoint


def probe_rows(seed=3):
    """PROBE decode-like rows: hidden, 6 distinct global experts each (about half on this rank), FP32 weights."""
    g = torch.Generator(device=DEVICE).manual_seed(seed)
    x = torch.randn(PROBE, DIM, device=DEVICE, generator=g).bfloat16()
    idx = torch.rand(PROBE, EXPERTS, device=DEVICE, generator=g).argsort(-1)[:, :TOPK].int()
    w = torch.rand(PROBE, TOPK, device=DEVICE, generator=g) + 0.05
    return x, idx, (w / w.sum(-1, keepdim=True) * 1.5).float()


def receive_buffer(capacity, fill0, fill1, probe, *, concentrate=False, probe_slab=1, seed=11):
    """The EP receive layout [2 x capacity] that RoutedExperts.local sees: slab s holds source rank s's rows, the probe
    rows at the start of `probe_slab` followed by `fill1` other rows, `fill0` other rows in the other slab, the rest
    inactive. `concentrate`: other rows route to the probe rows' experts (large per-expert M for them)."""
    x, idx, w = probe
    g = torch.Generator(device=DEVICE).manual_seed(seed)
    rows = 2 * capacity
    hidden = torch.zeros(rows, DIM, device=DEVICE, dtype=torch.bfloat16)
    indices = torch.full((rows, TOPK), EXPERTS, device=DEVICE, dtype=torch.int32)
    weights = torch.zeros(rows, TOPK, device=DEVICE, dtype=torch.float32)
    p0 = probe_slab * capacity
    hidden[p0:p0 + PROBE], indices[p0:p0 + PROBE], weights[p0:p0 + PROBE] = x, idx, w
    other_slab = 1 - probe_slab
    spans = [(other_slab * capacity, fill0), (p0 + PROBE, fill1)]
    pool = torch.unique(idx.flatten())
    for start, count in spans:
        if not count:
            continue
        hidden[start:start + count] = torch.randn(count, DIM, device=DEVICE, generator=g).bfloat16()
        if concentrate and pool.numel() >= TOPK:
            pick = torch.rand(count, pool.numel(), device=DEVICE, generator=g).argsort(-1)[:, :TOPK]
            indices[start:start + count] = pool[pick].int()
        else:
            indices[start:start + count] = torch.rand(count, EXPERTS, device=DEVICE, generator=g).argsort(-1)[
                :, :TOPK].int()
        ww = torch.rand(count, TOPK, device=DEVICE, generator=g) + 0.05
        weights[start:start + count] = ww / ww.sum(-1, keepdim=True) * 1.5
    return (hidden, indices, weights), slice(p0, p0 + PROBE)


# (capacity per source, other rows in the other slab, other rows after the probe, concentrate, probe slab)
MOE_CASES = {
    "alone_c8": (8, 0, 0, False, 1),
    "decode_graph_c12": (12, 12, 0, False, 1),  # reference: rank 0's 12 verify rows; rank 1's 8 + 4 padding
    "decode_graph_c16": (16, 12, 0, False, 1),
    "c32_full": (32, 32, 24, False, 1),  # receive M = 64 (lane C's CP bucket 32)
    "mixed_consumer_c64": (64, 48, 4, False, 1),  # step 15's consumer bucket: 12 + 36 rows / 8 + 4 rows
    "mixed_consumer_c64_conc": (64, 48, 4, True, 1),
    "c64_probe_slab0": (64, 4, 48, False, 0),
    "c128_full": (128, 128, 120, False, 1),
    "c512_conc": (512, 500, 400, True, 1),
    "producer_c2080": (2080, 2060, 12, False, 1),  # step 15's producer bucket
    "producer_c2080_conc": (2080, 2060, 12, True, 1),
    "c4096_full": (4096, 4096, 4088, False, 1),
}


def _w4a16(packed, extra, inputs):
    from resin_models_cuda.deepseek_v41.hopper import w4a16_moe

    return w4a16_moe(*inputs, *packed, *extra, start=0, local=LOCAL)


def test_w4a16_moe_row_invariance(w4a16):
    packed, extra, _ = w4a16
    probe = probe_rows()
    base_inputs, base_rows = receive_buffer(*MOE_CASES["alone_c8"][:3], probe)
    base = _w4a16(packed, extra, base_inputs)[base_rows].clone()
    assert torch.isfinite(base.float()).all()
    for name, (cap, f0, f1, conc, slab) in MOE_CASES.items():
        inputs, rows = receive_buffer(cap, f0, f1, probe, concentrate=conc, probe_slab=slab)
        outs = [_w4a16(packed, extra, inputs)[rows].clone() for _ in range(REPEATS)]
        equal, n, mx = diff(outs[0], base)
        repeat_equal = all(torch.equal(o, outs[0]) for o in outs[1:])
        local_idx = inputs[1][(inputs[1] >= 0) & (inputs[1] < LOCAL)]
        per_expert = torch.bincount(local_idx.long(), minlength=LOCAL)
        probe_experts = torch.unique(probe[1][(probe[1] < LOCAL)]).long()
        record("a_w4a16_moe_row_invariance", case=name, capacity=cap, M=2 * cap, other_rows=f0 + f1,
               concentrate=conc, probe_slab=slab, probe_bit_equal_vs_alone=equal, differing=n, max_abs=mx,
               repeats=REPEATS, run_to_run_equal=repeat_equal,
               probe_expert_rows_max=int(per_expert[probe_experts].max()) if probe_experts.numel() else 0,
               kernel="hopper.w4a16_moe (FlashInfer SM90 CUTLASS W4A16, lane M fused prep)")


def test_w4a16_moe_graph_vs_eager(w4a16):
    packed, extra, _ = w4a16
    probe = probe_rows()
    for name in ("decode_graph_c12", "mixed_consumer_c64", "producer_c2080"):
        cap, f0, f1, conc, slab = MOE_CASES[name]
        inputs, rows = receive_buffer(cap, f0, f1, probe, concentrate=conc, probe_slab=slab)
        static = [t.clone() for t in inputs]
        eager = _w4a16(packed, extra, static).clone()
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            _w4a16(packed, extra, static)
        torch.cuda.current_stream().wait_stream(side)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = _w4a16(packed, extra, static)
        captured.fill_(float("nan"))
        graph.replay()
        torch.cuda.synchronize()
        equal, n, mx = diff(captured, eager)
        record("a_w4a16_moe_graph_vs_eager", case=name, M=2 * cap, bit_equal=equal, differing=n, max_abs=mx)


# ------------------------------------------------------------------------------------------- (b) vLLM Humming MoE


def _vllm_experts(checkpoint, deterministic):
    try:
        from resin_models_cuda.deepseek_v41.vllm_moe import VllmHummingExperts, importable
    except Exception as error:  # noqa: BLE001
        pytest.skip(f"vLLM MoE port not in this tree: {error}")
    if not importable():
        pytest.skip("humming does not import in this image")
    return VllmHummingExperts(*(t.clone() for t in checkpoint), start=0, num_experts=EXPERTS, swiglu_limit=10.0,
                              deterministic=deterministic)


@pytest.mark.parametrize("deterministic", [True, False], ids=["deterministic", "stream_k"])
def test_vllm_moe_row_invariance(w4a16, deterministic):
    experts = _vllm_experts(w4a16[2], deterministic)
    probe = probe_rows()
    base_inputs, base_rows = receive_buffer(*MOE_CASES["alone_c8"][:3], probe)
    base = experts(*base_inputs)[base_rows].clone()
    for name, (cap, f0, f1, conc, slab) in MOE_CASES.items():
        inputs, rows = receive_buffer(cap, f0, f1, probe, concentrate=conc, probe_slab=slab)
        outs = [experts(*inputs)[rows].clone() for _ in range(REPEATS)]
        equal, n, mx = diff(outs[0], base)
        repeat_equal = all(torch.equal(o, outs[0]) for o in outs[1:])
        record("b_vllm_moe_row_invariance", deterministic=deterministic, case=name, capacity=cap, M=2 * cap,
               other_rows=f0 + f1, concentrate=conc, probe_bit_equal_vs_alone=equal, differing=n, max_abs=mx,
               repeats=REPEATS, run_to_run_equal=repeat_equal,
               kernel="vllm_moe.VllmHummingExperts (Humming W4A8 indexed GEMM)")


# ------------------------------------------------------------------------------------------------------ (c) routers


@pytest.fixture(scope="module")
def gate_weights():
    g = torch.Generator(device=DEVICE).manual_seed(5)
    weight = (torch.randn(EXPERTS, DIM, device=DEVICE, generator=g) * DIM ** -0.5).bfloat16()
    bias = torch.randn(EXPERTS, device=DEVICE, generator=g) * 0.05
    return weight, bias


def test_decode_router_row_invariance(gate_weights):
    """The decode router (router.route since it replaced lane_m.fused_gate: one configuration for every row count)
    for the first rows of batches of R rows."""
    from resin_models_cuda.deepseek_v41.router import route as invariant_route

    weight, bias = gate_weights
    g = torch.Generator(device=DEVICE).manual_seed(9)
    hidden = torch.randn(64, DIM, device=DEVICE, generator=g).bfloat16()

    def route(rows):
        return invariant_route(hidden[:rows].contiguous(), weight, bias, topk=TOPK, temperature=1.0,
                               route_scale=1.5, normalize=True)

    base_w, base_i = route(PROBE)
    one_w, one_i = route(1)
    for rows in (1, 2, 4, 8, 12, 16, 17, 20, 24, 32, 64):
        w, i = route(rows)
        repeat = [route(rows) for _ in range(REPEATS)]
        n = min(rows, PROBE)
        ref_w, ref_i = (base_w[:n], base_i[:n]) if rows >= PROBE else (route(PROBE)[0][:n], route(PROBE)[1][:n])
        record("c_decode_router_row_invariance", rows=rows, kernel="router.route",
               weights_bit_equal_vs_8=bool(torch.equal(w[:n], ref_w)),
               indices_equal_vs_8=bool(torch.equal(i[:n], ref_i)),
               row0_weights_equal_vs_1=bool(torch.equal(w[:1], one_w)),
               weight_max_abs_vs_8=float((w[:n] - ref_w).abs().max()),
               run_to_run_equal=all(torch.equal(x[0], w) and torch.equal(x[1], i) for x in repeat))


def _token_router(hidden, weight, bias):
    """Gate.forward's torch path (prefill rows, input_ids given): FP32 GEMM, sqrt(softplus), biased top-k."""
    import torch.nn.functional as F

    scores = F.softplus(F.linear(hidden.float(), weight.float())).sqrt()
    indices = (scores + bias).topk(TOPK, dim=-1).indices
    weights = scores.gather(-1, indices)
    return weights / (weights.sum(-1, keepdim=True) + 1e-20) * 1.5, indices.int()


def test_token_router_padded_m(gate_weights):
    """The same 2,048 tokens routed in batches of M (the rest zero padding, as a captured prefill region pads) vs in
    one batch of 2,048: FP32 weight bits and top-k sets (candidate (2): a 1-ulp score change flipping a near tie)."""
    weight, bias = gate_weights
    g = torch.Generator(device=DEVICE).manual_seed(13)
    tokens = torch.randn(2048, DIM, device=DEVICE, generator=g).bfloat16()
    ref_w, ref_i = _token_router(tokens, weight, bias)
    for chunk, padded in ((4, 16), (4, 2048), (36, 64), (64, 64), (512, 512), (896, 2048), (2048, 2080)):
        ws, ids = [], []
        for start in range(0, 2048, chunk):
            part = tokens[start:start + chunk]
            buf = torch.zeros(padded, DIM, device=DEVICE, dtype=torch.bfloat16)
            buf[:part.shape[0]] = part
            w, i = _token_router(buf, weight, bias)
            ws.append(w[:part.shape[0]])
            ids.append(i[:part.shape[0]])
        w, i = torch.cat(ws), torch.cat(ids)
        sets_differ = int((i.sort(-1).values != ref_i.sort(-1).values).any(-1).sum())
        record("c_token_router_padded_m", rows_per_call=chunk, padded_m=padded,
               rows_with_weight_bits_differing=int((w != ref_w).any(-1).sum()),
               weight_max_abs=float((w - ref_w).abs().max()), rows_with_topk_set_flip=sets_differ, tokens=2048)


# ----------------------------------------------------------------------------------------------- (d) attention etc.


def _k1_setup(rows_max=32, *, valid_ext=512, seed=21):
    """K1 decode inputs for rows_max verify rows: FP8 window rows (128 per page) and FP4 C1 rows (128 per page),
    128 window keys and 512 extra keys per row (`valid_ext` of them valid, the rest -1)."""
    from resin_models_cuda.deepseek_v41.attention import _cos_sin, pack_kv
    from resin_models_cuda.deepseek_v41.primitives import precompute_freqs_cis
    from types import SimpleNamespace

    torch.manual_seed(seed)
    f = precompute_freqs_cis(64, 8192, 65536, 160000.0, 16, 32, 1).to(DEVICE)
    attn = SimpleNamespace(n_local_heads=64, head_dim=512, n_local_groups=8, cos_sin=_cos_sin(f),
                           attn_sink=torch.randn(64, device=DEVICE) * 2, softmax_scale=512 ** -0.5,
                           native_row_overflow=torch.zeros(2, dtype=torch.bool, device=DEVICE))
    n_win, n_ext = 64 * 128, 64 * 128
    w_rows = pack_kv(torch.randn(n_win, 512, device=DEVICE, dtype=torch.bfloat16), fp4=False)
    e_rows = pack_kv(torch.randn(n_ext, 512, device=DEVICE, dtype=torch.bfloat16), fp4=True)
    window = w_rows.reshape(-1, 128, 1, w_rows.shape[-1]).clone()
    extra = e_rows.reshape(-1, 128, 1, e_rows.shape[-1]).clone()
    q = torch.randn(rows_max, 64 * 512, device=DEVICE, dtype=torch.bfloat16)
    pos = torch.randint(6000, 8000, (rows_max,), device=DEVICE)
    win = torch.stack([torch.randperm(n_win, device=DEVICE)[:128] for _ in range(rows_max)]).int()
    ext = torch.stack([torch.randperm(n_ext, device=DEVICE)[:512] for _ in range(rows_max)]).int()
    ext[:, valid_ext:] = -1
    return attn, window, extra, q, pos, win, ext


def _k1(attn, window, extra, q, pos, win, ext):
    from resin_models_cuda.deepseek_v41.hopper import native_sparse_attention

    (out,) = native_sparse_attention(attn, q, pos, window, win, extra_cache=extra, extra_indices=ext)
    return out


def _k1_plan(rows, n_tiles):
    """The (splits, tiles per split) kernel_fn selects for this call under the module's current settings."""
    from resin_models_cuda.deepseek_v41.sm90 import k1_sparse_mla as k1

    sms = torch.cuda.get_device_properties(DEVICE).multi_processor_count
    select = getattr(k1, "_select_plan", None)
    if select is not None:
        return select(rows, n_tiles, sms)
    if k1.SPLIT_OVERRIDE:
        tps = -(-n_tiles // k1.SPLIT_OVERRIDE)
        return -(-n_tiles // tps), tps
    return k1._plan(rows, n_tiles, sms)


# K1 plan settings under test: "rows" = the per-call plan (before the fix), "invariantR" = the row-count-invariant plan
# for a runner whose largest decode call has R rows, "split5" = SPLIT_OVERRIDE 5.
K1_PLANS = ("rows", "invariant32", "invariant64", "split5")


class _k1_settings:
    def __init__(self, plan):
        self.plan = plan

    def __enter__(self):
        from resin_models_cuda.deepseek_v41.sm90 import k1_sparse_mla as k1

        self.k1 = k1
        self.saved = (k1.SPLIT_OVERRIDE, getattr(k1, "PLAN_MODE", None), getattr(k1, "INVARIANT_ROWS", None))
        k1.SPLIT_OVERRIDE = 5 if self.plan == "split5" else None
        if self.plan.startswith("invariant"):
            if not hasattr(k1, "PLAN_MODE"):
                pytest.skip("this tree's K1 has no invariant plan")
            k1.PLAN_MODE, k1.INVARIANT_ROWS = "invariant", int(self.plan.removeprefix("invariant"))
        elif hasattr(k1, "PLAN_MODE"):
            k1.PLAN_MODE = "rows"
        return self

    def __exit__(self, *exc):
        k1 = self.k1
        k1.SPLIT_OVERRIDE = self.saved[0]
        if self.saved[1] is not None:
            k1.PLAN_MODE, k1.INVARIANT_ROWS = self.saved[1], self.saved[2]


@pytest.mark.parametrize("plan", K1_PLANS)
@pytest.mark.parametrize("valid_ext", [512, 128], ids=["long_context", "short_context"])
def test_k1_row_invariance(valid_ext, plan):
    """The first PROBE rows of K1 at R rows (R >= PROBE: real rows; 'graph' layout: rows past PROBE are padding without
    keys, as in the captured decode graph) vs at PROBE rows, under each K1 plan setting."""
    from resin_models_cuda.deepseek_v41.hopper import _k1_kernel

    if os.environ.get("ARC_HOPPER_ATTN", "native") != "native" or _k1_kernel() is None:
        pytest.skip("K1 not selected")
    with _k1_settings(plan):
        attn, window, extra, q, pos, win, ext = _k1_setup(64, valid_ext=valid_ext)
        n_tiles = 128 // 32 + 512 // 32
        base = _k1(attn, window, extra, q[:PROBE], pos[:PROBE], win[:PROBE], ext[:PROBE]).clone()
        one = _k1(attn, window, extra, q[:1], pos[:1], win[:1], ext[:1]).clone()
        bound = int(plan.removeprefix("invariant")) if plan.startswith("invariant") else None
        failures = []
        for rows in (1, 2, 4, 8, 12, 16, 20, 24, 32, 48, 64):
            for layout in ("real", "graph"):
                if layout == "graph" and rows <= PROBE:
                    continue
                w, e = win[:rows].clone(), ext[:rows].clone()
                if layout == "graph":
                    w[PROBE:], e[PROBE:] = -1, -1
                outs = [_k1(attn, window, extra, q[:rows], pos[:rows], w, e).clone() for _ in range(3)]
                n = min(rows, PROBE)  # fewer rows than PROBE: those rows against the same rows of the 8-row call
                equal, nd, mx = diff(outs[0][:n], base[:n])
                same_plan = _k1_plan(rows, n_tiles) == _k1_plan(PROBE, n_tiles)
                repeat = all(torch.equal(o, outs[0]) for o in outs[1:])
                record("d_k1_row_invariance", plan=plan, rows=rows, layout=layout, valid_extra_keys=valid_ext,
                       plan_selected=list(_k1_plan(rows, n_tiles)), plan_at_8=list(_k1_plan(PROBE, n_tiles)),
                       shared_rows_bit_equal_vs_8_rows=equal, differing=nd, max_abs=mx,
                       row0_bit_equal_vs_1_row=bool(torch.equal(outs[0][:1], one)), run_to_run_equal=repeat)
                if not repeat:
                    failures.append((rows, layout, "run to run"))
                if (plan == "split5" or (bound and rows <= bound)) and not equal:
                    failures.append((rows, layout, "invariant plan changed bits"))
                if plan == "rows" and not same_plan and equal:  # negative control: another partition, other bits
                    failures.append((rows, layout, "per-call plan with another partition gave equal bits"))
        assert not failures, failures


# (local verify rows run eagerly in a MIXED step, rows of the DP decode graph at the common bucket): step 15 is
# (8, 12); the others are what 1-8 decoders per rank give with K = 3.
K1_GRAPH_PAIRS = ((4, 8), (8, 12), (8, 16), (12, 16), (4, 12), (16, 20), (20, 24), (8, 32), (12, 12), (24, 64))


@pytest.mark.parametrize("plan", K1_PLANS)
def test_k1_graph_vs_eager(plan):
    """The mixed-vs-reference comparison itself: K1 for L real rows eagerly vs the same rows inside a CUDA graph
    captured at G rows (G - L padding rows without keys), plus graph(G) vs eager(G)."""
    from resin_models_cuda.deepseek_v41.hopper import _k1_kernel

    if _k1_kernel() is None:
        pytest.skip("K1 not selected")
    with _k1_settings(plan):
        attn, window, extra, q, pos, win, ext = _k1_setup(64)
        n_tiles = 128 // 32 + 512 // 32
        for local, rows in K1_GRAPH_PAIRS:
            w, e = win[:rows].clone(), ext[:rows].clone()
            w[local:], e[local:] = -1, -1
            static = [q[:rows].clone(), pos[:rows].clone(), w, e]
            eager_g = _k1(attn, window, extra, *static).clone()
            eager_l = _k1(attn, window, extra, q[:local], pos[:local], win[:local], ext[:local]).clone()
            side = torch.cuda.Stream()
            side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side):
                _k1(attn, window, extra, *static)
            torch.cuda.current_stream().wait_stream(side)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                captured = _k1(attn, window, extra, *static)
            captured.fill_(float("nan"))
            graph.replay()
            torch.cuda.synchronize()
            g_vs_eg = diff(captured, eager_g)
            g_vs_el = diff(captured[:local], eager_l)
            bound = int(plan.removeprefix("invariant")) if plan.startswith("invariant") else None
            assert g_vs_eg[0], (local, rows, "graph differs from eager at the same rows")
            if plan == "split5" or (bound and rows <= bound):
                assert g_vs_el[0], (local, rows, "invariant plan: padded graph rows differ from eager rows")
            if plan == "rows" and _k1_plan(local, n_tiles) != _k1_plan(rows, n_tiles):
                assert not g_vs_el[0], (local, rows, "negative control: another partition gave equal bits")
            record("d_k1_graph_vs_eager", plan=plan, eager_rows=local, graph_rows=rows,
                   plan_eager=list(_k1_plan(local, n_tiles)), plan_graph=list(_k1_plan(rows, n_tiles)),
                   graph_vs_eager_same_rows_bit_equal=g_vs_eg[0], graph_local_rows_vs_eager_bit_equal=g_vs_el[0],
                   differing=g_vs_el[1], max_abs=g_vs_el[2], rel_max=g_vs_el[2] / float(eager_l.float().abs().max()))
            del graph


@pytest.mark.parametrize("plan", ["rows", "invariant64"])
def test_k1_short_row_among_long_rows(plan):
    """A short-context row (fewer valid compressed keys than the top-k, its extra indices padded with -1) in a call
    of 16 with long-context rows, vs alone and vs among short rows: under the invariant plan its bits never change (the tile
    count comes from the fixed key widths, not from the valid keys); the per-call plan changes them with the row count.
    Also the long rows among short ones."""
    from resin_models_cuda.deepseek_v41.hopper import _k1_kernel

    if _k1_kernel() is None:
        pytest.skip("K1 not selected")
    with _k1_settings(plan):
        attn, window, extra, q, pos, win, ext = _k1_setup(16, valid_ext=512, seed=23)
        short = ext.clone()
        short[:, 96:] = -1  # 96 valid compressed keys (a ~100-token context), the rest -1
        cases = {}
        n = 16  # a call size whose per-call plan differs from one row's (old and fitted K1 cost constants)
        layouts = (("short_alone", short[:1]), ("short_first_of_n_long", torch.cat((short[:1], ext[1:n]))),
                   ("short_first_of_n_short", short[:n]))
        for name, rows_ext in layouts:
            rows = rows_ext.shape[0]
            cases[name] = _k1(attn, window, extra, q[:rows], pos[:rows], win[:rows], rows_ext)[:1].clone()
        long_alone = _k1(attn, window, extra, q[1:2], pos[1:2], win[1:2], ext[1:2]).clone()
        long_among_short = _k1(attn, window, extra, q[:n], pos[:n], win[:n],
                               torch.cat((short[:1], ext[1:2], short[2:n])))[1:2].clone()
        alone = cases["short_alone"]
        results = {"short_among_long_vs_alone": bool(torch.equal(cases["short_first_of_n_long"], alone)),
                   "short_among_short_vs_alone": bool(torch.equal(cases["short_first_of_n_short"], alone)),
                   "long_among_short_vs_alone": bool(torch.equal(long_among_short, long_alone))}
        record("d_k1_short_row_among_long_rows", plan=plan, valid_short_keys=96, valid_long_keys=512, rows=[1, n],
               plan_1=list(_k1_plan(1, 20)), plan_n=list(_k1_plan(n, 20)), **results)
        if plan == "invariant64":
            assert all(results.values()), results
        else:
            assert _k1_plan(1, 20) != _k1_plan(n, 20) and not all(results.values()), results


def _index_scores(rows, lengths, width, seed=31):
    """BF16 index-logit rows: non-negative weighted sums (as relu(q.k) x w summed over heads), -inf past the length."""
    g = torch.Generator(device=DEVICE).manual_seed(seed)
    scores = torch.full((rows, width), float("-inf"), device=DEVICE)
    for r in range(rows):
        n = int(lengths[r])
        parts = torch.relu(torch.randn(n, 32, device=DEVICE, generator=g)) * torch.rand(32, device=DEVICE,
                                                                                       generator=g)
        scores[r, :n] = parts.sum(-1)
    return scores.bfloat16()


def test_deepselect_width_and_rows():
    """Layer 2's decode top-k (hopper.topk_indices, DeepSelect) at the eager width (max(capacity rounded, 16,384) =
    16,384) vs the graph width (65,536), 8 vs 12 rows, k = 512 of 2.6k-6.2k BF16 logits (many ties at the k-th
    value)."""
    from resin_models_cuda.deepseek_v41.hopper import _deep_select, topk_indices, topk_indices_torch

    lengths = torch.tensor([2600, 2601, 2602, 2603, 6200, 6201, 6202, 6203, 900, 901, 902, 903], device=DEVICE,
                           dtype=torch.int32)
    wide = _index_scores(12, lengths, 65536)
    narrow = wide[:, :16384].contiguous()
    base = topk_indices(narrow[:PROBE].contiguous(), 512, lengths[:PROBE])
    ties = 0
    for r in range(PROBE):
        vals = narrow[r, : int(lengths[r])].float()
        kth = vals.topk(512).values[-1]
        ties += int(((vals == kth).sum() > 1) and ((vals > kth).sum() < 512))
    cases = {"narrow_12rows": (narrow, 12), "wide_8rows": (wide[:PROBE].contiguous(), PROBE),
             "wide_12rows": (wide, 12)}
    for name, (scores, rows) in cases.items():
        outs = [topk_indices(scores, 512, lengths[:rows]) for _ in range(REPEATS)]
        record("d_deepselect_width_rows", case=name, width=scores.shape[1], rows=rows, k=512,
               rows_with_ties_at_kth=ties, first8_equal_vs_narrow8=bool(torch.equal(outs[0][:PROBE], base)),
               run_to_run_equal=all(torch.equal(o, outs[0]) for o in outs[1:]),
               deepselect=_deep_select() is not None,
               equal_to_torch_topk=bool(torch.equal(outs[0], topk_indices_torch(scores, 512, lengths[:rows]))))


def test_fp4_index_logits_rows_and_width():
    """hopper.fp4_paged_mqa_logits (the FP4 index logits, BF16 out) for 8 rows vs the same rows among 12, and width
    16,384 vs 65,536 (first 16,384 columns)."""
    from resin_models_cuda.deepseek_v41.hopper import fp4_paged_mqa_logits

    g = torch.Generator(device=DEVICE).manual_seed(41)
    rows, heads, pages, tokens = 12, 32, 64, 128
    q = torch.randn(rows, heads, 128, device=DEVICE, generator=g).bfloat16()
    weights = torch.randn(rows, heads, device=DEVICE, generator=g).bfloat16()
    # Page layout (the kernel's): tokens x 64 B of packed e2m1, then tokens x 4 UE8M0 scale bytes.
    flat = torch.randint(0, 256, (pages, tokens * 68), device=DEVICE, dtype=torch.uint8, generator=g)
    flat[:, tokens * 64:] = torch.randint(120, 127, (pages, tokens * 4), device=DEVICE, dtype=torch.uint8,
                                          generator=g)
    cache = flat.view(pages, tokens, 1, 68)
    table = torch.stack([torch.randperm(pages, device=DEVICE)[:56] for _ in range(rows)]).int()
    lengths = torch.tensor([2600, 2601, 2602, 2603, 6200, 6201, 6202, 6203, 900, 901, 902, 903], device=DEVICE,
                           dtype=torch.int32)
    a = fp4_paged_mqa_logits(q[:PROBE], weights[:PROBE], cache, table[:PROBE], lengths[:PROBE], 16384).clone()
    b = fp4_paged_mqa_logits(q, weights, cache, table, lengths, 16384).clone()
    c = fp4_paged_mqa_logits(q[:PROBE], weights[:PROBE], cache, table[:PROBE], lengths[:PROBE], 65536).clone()
    repeat = [fp4_paged_mqa_logits(q, weights, cache, table, lengths, 16384) for _ in range(REPEATS)]
    record("d_fp4_index_logits", rows=[PROBE, rows], widths=[16384, 65536], nan=int(torch.isnan(b.float()).sum()),
           finite_valid=bool(all(torch.isfinite(b[r, : int(lengths[r])].float()).all() for r in range(rows))),
           rows_8_vs_12_bit_equal=bool(torch.equal(a, b[:PROBE])),
           width_16384_vs_65536_bit_equal=bool(torch.equal(a, c[:, :16384])),
           run_to_run_equal=all(torch.equal(r, b) for r in repeat))


# ------------------------------------------------------------------------------- K1 split plans: cost of each partition

K1_TIMING_ROWS = (1, 2, 4, 8, 12, 16, 24, 32, 48, 64, 96, 128, 256)


def _k1_shape_inputs(kind, rows_max):
    """K1 decode layers: '20' = 128 window + 512 FP4 C1 keys (every ratio > 0 layer), '4' = window only (ratio-0
    layers, DSpark stage verify), '5' = window + 8 FP8 draft keys (DSpark draft attention)."""
    attn, window, extra, q, pos, win, ext = _k1_setup(rows_max)
    if kind == "20":
        return attn, window, extra, q, pos, win, ext
    if kind == "4":
        return attn, window, None, q, pos, win, None
    draft = torch.stack([torch.randperm(window.shape[0] * 128, device=DEVICE)[:8] for _ in range(rows_max)]).int()
    return attn, window, window, q, pos, win, draft


def _k1_call(attn, window, extra, q, pos, win, ext):
    from resin_models_cuda.deepseek_v41.hopper import native_sparse_attention

    if extra is None:
        return native_sparse_attention(attn, q, pos, window, win)[0]
    return native_sparse_attention(attn, q, pos, window, win, extra_cache=extra, extra_indices=ext)[0]


def _k1_time_us(args, calls=10, replays=20):
    """Device time per K1 call: a CUDA graph of `calls` back-to-back calls, replayed `replays` times (median of 3)."""
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        _k1_call(*args)
    torch.cuda.current_stream().wait_stream(side)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(calls):
            _k1_call(*args)
    graph.replay()
    torch.cuda.synchronize()
    samples = []
    for _ in range(3):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(replays):
            graph.replay()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end) * 1e3 / (calls * replays))
    del graph
    return sorted(samples)[1]


@pytest.mark.parametrize("kind", ["20", "4", "5"], ids=["c1_20tiles", "window_4tiles", "draft_5tiles"])
def test_k1_plan_timing(kind):
    """Microseconds per K1 call at each row count for today's per-call plan and for every fixed partition of the
    key tiles (SPLIT_OVERRIDE), so a row-count-invariant plan can be chosen per tile count from measurements."""
    from resin_models_cuda.deepseek_v41.hopper import _k1_kernel
    from resin_models_cuda.deepseek_v41.sm90 import k1_sparse_mla as k1

    if _k1_kernel() is None:
        pytest.skip("K1 not selected")
    n_tiles = int(kind)
    splits = sorted({-(-n_tiles // -(-n_tiles // s)) for s in range(1, n_tiles + 1)})
    attn, window, extra, q, pos, win, ext = _k1_shape_inputs(kind, max(K1_TIMING_ROWS))
    saved, saved_mode = k1.SPLIT_OVERRIDE, getattr(k1, "PLAN_MODE", None)
    try:
        for rows in K1_TIMING_ROWS:
            args = (attn, window, extra, q[:rows], pos[:rows], win[:rows], None if ext is None else ext[:rows])
            k1.SPLIT_OVERRIDE = None
            if hasattr(k1, "PLAN_MODE"):
                k1.PLAN_MODE = "rows"
            today = _k1_time_us(args)
            fixed = {}
            for s in splits:
                k1.SPLIT_OVERRIDE = s
                fixed[s] = round(_k1_time_us(args), 2)
            k1.SPLIT_OVERRIDE = None
            sms = torch.cuda.get_device_properties(DEVICE).multi_processor_count
            invariant = ({r: list(k1._invariant_plan_for(r, n_tiles, sms)) for r in (8, 16, 32, 64, 96, 128)}
                         if hasattr(k1, "_invariant_plan_for") else None)
            record("k1_plan_timing", n_tiles=n_tiles, rows=rows, plan_today=list(k1._plan(rows, n_tiles, sms)),
                   us_today=round(today, 2), us_fixed_by_splits=fixed, invariant_plan_by_runner_rows=invariant)
    finally:
        k1.SPLIT_OVERRIDE = saved
        if hasattr(k1, "PLAN_MODE"):
            k1.PLAN_MODE = saved_mode
