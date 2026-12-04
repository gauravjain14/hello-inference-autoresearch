"""Batch-invariant router (resin_models_cuda/deepseek_v41/router.py) on 1x H200: one record per case to
$ARC_OPTEST_REPORT.

(a) a probe token's weights and indices are bit-identical for any row count 1..8,192, any position in the call,
    zero or garbage padding, graph capture or eager, PDL on or off, any rows-per-program, decode-path (no token
    ids) or prefill-path (token ids) calls, and over 10 repeats;
(b) accuracy against an FP64 implementation of the checkpoint's routing, next to the torch FP32 path (what
    prefill used before; the previous decode kernel was compared at 0903ef1, see docs/lane_m_notes.md);
(c) top-k agreement with those paths on the checkpoint's own router weights (realistic random hidden states:
    RMS-normalized Gaussian rows times the layer's FFN norm weight);
(d) time per call (CUDA graph replay) at decode and prefill row counts.

Every test runs for both logit kernels (the `impl` parameter): "chunk" (_router_chunk_logits, the default) and "dot"
(_router_dot_logits, RESIN_M_ROUTER_DOT), each held to the same invariance, accuracy and agreement bars.
"""

import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 9,
    reason="sm90 router kernels",
)
DEVICE = torch.device("cuda", 0)
DIM, SCALE, IMAGE_TOKEN = 5120, 1.5, 129264
LAYERS = (
    3,
    20,
    39,
)  # target layers whose router weights the tests load (C2, C1 and SWA-only layers)
DSPARK = 0  # DSpark stage whose 128-expert router the tests load
PROBES, REPEATS = 8, 10
ROW_COUNTS = (
    1,
    2,
    3,
    4,
    5,
    7,
    8,
    9,
    12,
    15,
    16,
    17,
    20,
    24,
    28,
    31,
    32,
    33,
    48,
    63,
    64,
    65,
    96,
    127,
    128,
    129,
    255,
    256,
    257,
    511,
    512,
    513,
    1000,
    1023,
    1024,
    1025,
    2047,
    2048,
    2049,
    2080,
    4095,
    4096,
    4097,
    8191,
    8192,
)
LAYERS_PER_CHUNK = 40  # MoE layers a prefill chunk passes through


IMPL = {"name": "chunk"}  # the logit kernel route() asks for (set by the autouse `impl` fixture)


@pytest.fixture(autouse=True, params=["chunk", "dot", "tc"])
def impl(request):
    IMPL["name"] = request.param
    yield request.param
    IMPL["name"] = "chunk"


def invariant_only():
    """The batch-invariance tests apply to the invariant kernels only: tc (cuBLAS) is deterministic, not invariant."""
    if IMPL["name"] == "tc":
        pytest.skip("RESIN_M_ROUTER_TC is not batch invariant (by design)")


def record(name, **metrics):
    row = {"test": name, "impl": IMPL["name"], "gpu": torch.cuda.get_device_name(0), **metrics}
    path = os.environ.get("ARC_OPTEST_REPORT")
    if path:
        with open(path, "a") as handle:
            handle.write(json.dumps(row, default=float) + "\n")
    print(json.dumps(row, default=float))


def _checkpoint(names):
    """The named tensors from the local DeepSeek-V4.1-Flash checkpoint ({} when it is not available)."""
    try:
        from huggingface_hub import snapshot_download
        from safetensors import safe_open

        root = Path(
            snapshot_download("deepseek-ai/DeepSeek-V4.1-Flash", local_files_only=True)
        )
        index = json.loads((root / "model.safetensors.index.json").read_text())[
            "weight_map"
        ]
    except Exception:  # noqa: BLE001
        return {}
    out = {}
    for name in names:
        if name in index:
            with safe_open(str(root / index[name]), "pt", device="cpu") as handle:
                out[name] = handle.get_tensor(name)
    return out


@pytest.fixture(scope="module")
def routers():
    """{label: SimpleNamespace(weight, bias, bias_vl, norm, topk, source)} for the tested router layers."""
    prefixes = {f"L{i}": f"layers.{i}" for i in LAYERS} | {
        f"dspark{DSPARK}": f"mtp.{DSPARK}"
    }
    parts = ("ffn.gate.weight", "ffn.gate.bias", "ffn.gate.bias_vl", "ffn_norm.weight")
    found = _checkpoint([f"{p}.{part}" for p in prefixes.values() for part in parts])
    g = torch.Generator(device=DEVICE).manual_seed(5)
    out = {}
    for label, prefix in prefixes.items():
        experts, topk = (128, 3) if label.startswith("dspark") else (384, 6)
        weight, bias, bias_vl, norm = (found.get(f"{prefix}.{part}") for part in parts)
        if weight is None or bias is None or norm is None:  # realistic random stand-in
            out[label] = SimpleNamespace(
                weight=(
                    torch.randn(experts, DIM, generator=g, device=DEVICE) * DIM**-0.5
                ).bfloat16(),
                bias=torch.randn(experts, generator=g, device=DEVICE) * 0.05,
                bias_vl=torch.randn(experts, generator=g, device=DEVICE) * 0.05,
                norm=(
                    1 + 0.1 * torch.randn(DIM, generator=g, device=DEVICE)
                ).bfloat16(),
                topk=topk,
                source="random",
            )
            continue
        # The engine builds its gate under a BF16 default dtype and casts the checkpoint tensor to it.
        out[label] = SimpleNamespace(
            weight=weight.to(DEVICE, torch.bfloat16),
            bias=bias.to(DEVICE, torch.float32),
            bias_vl=None if bias_vl is None else bias_vl.to(DEVICE, torch.float32),
            norm=norm.to(DEVICE, torch.bfloat16),
            topk=topk,
            source=f"checkpoint ({weight.dtype})",
        )
    return out


def hidden_rows(layer, rows, seed):
    """FFN inputs: RMS-normalized Gaussian rows times the layer's FFN norm weight, in BF16."""
    g = torch.Generator(device=DEVICE).manual_seed(seed)
    x = torch.randn(rows, DIM, generator=g, device=DEVICE)
    return (
        x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True)) * layer.norm.float()
    ).bfloat16()


def route(layer, hidden, **kwargs):
    from resin_models_cuda.deepseek_v41.router import route as invariant_route

    return invariant_route(
        hidden,
        layer.weight,
        layer.bias,
        topk=layer.topk,
        temperature=1.0,
        route_scale=SCALE,
        normalize=True,
        **({"dot": IMPL["name"] == "dot", "tc": IMPL["name"] == "tc"} | kwargs),
    )


def torch_route(layer, hidden):
    """The torch FP32 path (Gate.forward without the sm90 kernels; prefill rows used it)."""
    scores = F.softplus(F.linear(hidden.float(), layer.weight.float())).sqrt()
    indices = (scores + layer.bias).topk(layer.topk, dim=-1).indices
    weights = scores.gather(-1, indices)
    return weights / (weights.sum(-1, keepdim=True) + 1e-20) * SCALE, indices.int()


def fp64_route(layer, hidden, bias=None):
    scores = F.softplus(hidden.double() @ layer.weight.double().T).sqrt()
    biased = scores + (layer.bias if bias is None else bias).double()
    top = biased.topk(layer.topk + 1, dim=-1)
    indices = top.indices[:, : layer.topk]
    weights = scores.gather(-1, indices)
    margin = top.values[:, layer.topk - 1] - top.values[:, layer.topk]
    return (
        weights / (weights.sum(-1, keepdim=True) + 1e-20) * SCALE,
        indices,
        biased,
        margin,
    )


def same_rows(a, b):
    """Rows of two (weights, indices) results that are bit-identical in both."""
    return (a[0] == b[0]).all(-1) & (a[1] == b[1]).all(-1)


def place(probes, others, rows, seed):
    """A call of ``rows`` rows: the probes (or their first ``rows``) at random positions among ``others``."""
    count = min(rows, probes.shape[0])
    buf = others[:rows].clone()
    g = torch.Generator().manual_seed(seed)
    positions = torch.randperm(rows, generator=g)[:count].sort().values.to(DEVICE)
    buf[positions] = probes[:count]
    return buf, positions, count


def _graph(fn):
    torch.cuda.synchronize()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(2):
            fn()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = fn()
    return graph, out


def _time(graph, n=100):
    for _ in range(5):
        graph.replay()
    start, end = (
        torch.cuda.Event(enable_timing=True),
        torch.cuda.Event(enable_timing=True),
    )
    start.record()
    for _ in range(n):
        graph.replay()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) / n * 1e3


def _cold_time(fn, n=50):
    """Graph replay time of fn() with L2 flushed first (a 256 MB memset), minus the flush alone."""
    flush = torch.empty(256 << 20, dtype=torch.uint8, device=DEVICE)
    g_flush, _ = _graph(lambda: flush.zero_())
    g_both, _ = _graph(lambda: (flush.zero_(), fn()))
    return _time(g_both, n) - _time(g_flush, n)


# --------------------------------------------------------------------------------------------- (a) invariance


@pytest.mark.parametrize("label", ["L20", f"dspark{DSPARK}"])
def test_probe_rows_bit_invariant_across_row_counts(routers, label):
    invariant_only()
    layer = routers[label]
    probes = hidden_rows(layer, PROBES, seed=1)
    others = hidden_rows(layer, max(ROW_COUNTS), seed=2)
    alone = [route(layer, probes[i : i + 1]) for i in range(PROBES)]
    reference = (torch.cat([w for w, _ in alone]), torch.cat([i for _, i in alone]))
    together = route(layer, probes)
    assert same_rows(
        together, reference
    ).all(), "probes routed together differ from each alone"
    summary = {"new_differ": 0, "torch_differ": 0}
    torch_ref = torch_route(layer, probes)
    for rows in ROW_COUNTS:
        buf, positions, count = place(probes, others, rows, seed=rows)
        out = route(layer, buf)
        ok = same_rows(
            (out[0][positions], out[1][positions]),
            (reference[0][:count], reference[1][:count]),
        )
        repeats = (
            all(
                all(torch.equal(a, b) for a, b in zip(route(layer, buf), out))
                for _ in range(REPEATS)
            )
            if rows in (1, 4, 28, 2048, 8192)
            else None
        )
        old = torch_route(layer, buf)
        torch_ok = same_rows(
            (old[0][positions], old[1][positions]),
            (torch_ref[0][:count], torch_ref[1][:count]),
        )
        entry = {
            "rows": rows,
            "probes": count,
            "new_equal": int(ok.sum()),
            "repeats_equal": repeats,
            "torch_equal": int(torch_ok.sum()),
        }
        summary["new_differ"] += int(count - ok.sum())
        summary["torch_differ"] += int(count - torch_ok.sum())
        record("router_row_count_invariance", layer=label, source=layer.source, **entry)
        assert bool(ok.all()) and repeats in (None, True), entry
    record(
        "router_row_count_invariance_summary",
        layer=label,
        source=layer.source,
        row_counts=len(ROW_COUNTS),
        **summary,
    )


def test_padding_positions_and_rows_per_program(routers):
    """Padding to graph and region buckets (zeros, large finite values, NaN/Inf rows; with and without token ids
    and an image bias) and every rows-per-program value change no row; non-finite rows pick distinct experts
    below the expert count."""
    invariant_only()
    layer = routers["L20"]
    experts = layer.weight.shape[0]
    real = hidden_rows(layer, 100, seed=3)
    ids = torch.randint(0, 1000, (100,), device=DEVICE)
    ids[::7] = IMAGE_TOKEN
    image = dict(image_bias=layer.bias.flip(0), image_token_id=IMAGE_TOKEN)
    reference = route(layer, real)
    reference_ids = route(layer, real, input_ids=ids, **image)
    cases = {}
    for padded in (128, 2048, 2080):
        for fill in ("zero", "garbage", "nonfinite"):
            buf = torch.zeros(padded, DIM, device=DEVICE, dtype=torch.bfloat16)
            if fill == "garbage":
                buf.normal_(0, 30)
            if fill == "nonfinite":
                buf[100::2] = float("nan")
                buf[101::2, 0] = float("inf")
            buf[:100] = real
            out = route(layer, buf)
            cases[f"{fill}_to_{padded}"] = bool(
                same_rows((out[0][:100], out[1][:100]), reference).all()
            )
            padded_ids = torch.zeros(padded, device=DEVICE, dtype=ids.dtype)
            padded_ids[:100] = ids
            out_ids = route(layer, buf, input_ids=padded_ids, **image)
            cases[f"{fill}_to_{padded}_ids"] = bool(
                same_rows((out_ids[0][:100], out_ids[1][:100]), reference_ids).all()
            )
            if fill == "nonfinite":
                chosen = out[1][100:].long()
                cases[f"nonfinite_to_{padded}_valid_distinct"] = bool(
                    (chosen >= 0).all()
                    and (chosen < experts).all()
                    and (chosen.sort(-1).values.diff(dim=-1) > 0).all()
                )
    big = hidden_rows(layer, 8192, seed=4)
    big_ref = route(layer, big)
    for block_rows in (1, 7, 16, 64, 128, 512):
        out = route(layer, big, block_rows=block_rows)
        cases[f"block_rows_{block_rows}"] = all(
            torch.equal(a, b) for a, b in zip(out, big_ref)
        )
    record("router_padding_and_row_blocks", source=layer.source, **cases)
    assert all(cases.values()), cases


def test_graph_eager_and_pdl(routers):
    from resin_models_cuda.deepseek_v41 import lane_m

    layer = routers["L20"]
    cases = {}
    for rows in (4, 16, 28, 64, 2048):
        hidden = hidden_rows(layer, rows, seed=rows)
        eager = route(layer, hidden)
        for pdl in (False, True) if lane_m._HAS_GDC else (False,):
            lane_m.PDL_OVERRIDE = pdl
            static = torch.zeros_like(hidden)
            graph, out = _graph(lambda: route(layer, static))
            static.copy_(hidden)
            graph.replay()
            torch.cuda.synchronize()
            cases[f"rows{rows}_graph_pdl{int(pdl)}"] = all(
                torch.equal(a, b) for a, b in zip(out, eager)
            )
            cases[f"rows{rows}_eager_pdl{int(pdl)}"] = all(
                torch.equal(a, b) for a, b in zip(route(layer, hidden), eager)
            )
        lane_m.PDL_OVERRIDE = None
    record(
        "router_graph_eager_pdl", source=layer.source, has_gdc=lane_m._HAS_GDC, **cases
    )
    assert all(cases.values()), cases


def test_gate_decode_and_prefill_calls_agree(routers, monkeypatch):
    """Gate.forward on sm90: decode rows (no ids) and prompt rows (text ids) route bit-identically; image tokens
    select with bias_vl; the selection probe sees the kernel's own scores."""
    from resin_models_cuda.deepseek_v41 import hopper
    from resin_models_cuda.deepseek_v41.model import Gate

    layer = routers["L20"]
    args = SimpleNamespace(
        n_activated_experts=layer.topk,
        dim=DIM,
        n_routed_experts=layer.weight.shape[0],
        vision_n_layers=1,
        image_token_id=IMAGE_TOKEN,
        gate_temp=1.0,
        route_scale=SCALE,
        norm_topk_prob=True,
        score_func="sqrtsoftplus",
    )
    gate = Gate(args).to(DEVICE)
    bias_vl = layer.bias_vl if layer.bias_vl is not None else layer.bias.flip(0)
    with torch.no_grad():
        gate.weight.data, gate.bias.data, gate.bias_vl.data = (
            layer.weight,
            layer.bias,
            bias_vl,
        )
    gate.fused = True
    hidden = hidden_rows(layer, 64, seed=6)
    text = torch.randint(0, 1000, (64,), device=DEVICE)
    decode = gate(hidden, None)
    prefill = gate(hidden, text)
    ids = text.clone()
    ids[::3] = IMAGE_TOKEN
    image = gate(hidden, ids)
    rows = ids == IMAGE_TOKEN
    w64, i64, _, margin = fp64_route(
        layer, hidden, torch.where(rows[:, None], bias_vl, layer.bias)
    )
    clear = margin > 1e-6
    monkeypatch.setenv("ARC_DISCRETE_PROBE", "1")
    hopper.PROBE_STATS.clear()
    probed = gate(hidden, ids)
    stats = dict(hopper.PROBE_STATS.get(f"moe_gate_E{layer.weight.shape[0]}", {}))
    cases = {
        "decode_equals_prefill": all(
            torch.equal(a, b) for a, b in zip(decode, prefill)
        ),
        "text_rows_unchanged_by_image_rows": bool(
            same_rows(
                (image[0][~rows], image[1][~rows]), (decode[0][~rows], decode[1][~rows])
            ).all()
        ),
        "rows_match_fp64": bool(
            torch.equal(
                image[1].long()[clear].sort(-1).values, i64[clear].sort(-1).values
            )
        ),
        "probe_run_equal": all(torch.equal(a, b) for a, b in zip(probed, image)),
        "probe_rows": stats.get("rows", 0) == 64,
    }
    record(
        "router_gate_paths",
        source=layer.source,
        image_rows=int(rows.sum()),
        probe=stats,
        **cases,
    )
    assert all(cases.values()), cases


# ------------------------------------------------------------------------------- (b), (c) accuracy and agreement


@pytest.mark.parametrize("label", [f"L{i}" for i in LAYERS] + [f"dspark{DSPARK}"])
@pytest.mark.parametrize("rows", [4, 28, 8192])
def test_accuracy_and_topk_agreement(routers, label, rows):
    layer = routers[label]
    hidden = hidden_rows(layer, rows, seed=100 + rows)
    experts = layer.weight.shape[0]
    selection = torch.empty(rows, experts, device=DEVICE)
    new = route(layer, hidden, selection_out=selection)
    old = torch_route(layer, hidden)
    w64, i64, biased64, margin = fp64_route(layer, hidden)
    torch_selection = (
        F.softplus(F.linear(hidden.float(), layer.weight.float())).sqrt() + layer.bias
    )

    def sets(indices):
        return indices.long().sort(-1).values

    def stats(name, result, scores=None):
        weights, indices = result
        err = (weights.double() - w64).abs()
        out = {
            f"{name}_w_max": float(err.max()),
            f"{name}_w_mean": float(err.mean()),
            f"{name}_sets_equal_fp64": int((sets(indices) == sets(i64)).all(-1).sum()),
        }
        if scores is not None:
            score_err = (scores.double() - biased64).abs()
            out |= {
                f"{name}_score_max": float(score_err.max()),
                f"{name}_score_mean": float(score_err.mean()),
            }
        return out

    entry = {
        "rows": rows,
        "experts": experts,
        "topk": layer.topk,
        "source": layer.source,
        "rows_near_tie_1e-6": int((margin <= 1e-6).sum()),
        **stats("new", new, selection),
        **stats("torch", old, torch_selection),
        "new_vs_torch_sets_equal": int((sets(new[1]) == sets(old[1])).all(-1).sum()),
        "new_vs_torch_w_max": float((new[0] - old[0]).abs().max()),
    }
    record("router_accuracy", layer=label, **entry)
    clear = margin > 1e-6
    assert torch.equal(sets(new[1])[clear], sets(i64)[clear])
    if IMPL["name"] != "tc":  # tensor-core sums are held to the FP64 sets only (their error is recorded)
        assert entry["new_w_max"] < 2e-6
        assert entry["new_score_mean"] <= 1.5 * entry["torch_score_mean"] + 1e-9


# ------------------------------------------------------------------------------------------------- (d) timing


@pytest.mark.parametrize("label", ["L20", f"dspark{DSPARK}"])
def test_timing(routers, label):
    layer = routers[label]
    for rows in (1, 2, 4, 6, 8, 12, 16, 20, 24, 28, 32, 48, 64, 96, 128, 192):
        hidden = hidden_rows(layer, rows, seed=rows)
        entry = {
            "new_us": _time(_graph(lambda: route(layer, hidden))[0]),
            "torch_us": _time(_graph(lambda: torch_route(layer, hidden))[0]),
        }
        if rows in (4, 16, 28, 96, 192):
            entry["new_cold_us"] = _cold_time(lambda: route(layer, hidden))
        record("router_timing", layer=label, phase="decode", rows=rows, **entry)
    for rows in (512, 2048, 4096, 8192):
        hidden = hidden_rows(layer, rows, seed=rows)
        entry = {
            "new_us": _time(_graph(lambda: route(layer, hidden))[0], n=20),
            "torch_us": _time(_graph(lambda: torch_route(layer, hidden))[0], n=20),
        }
        for block_rows in (16, 32, 64, 128):
            entry[f"new_rows{block_rows}_us"] = _time(
                _graph(lambda: route(layer, hidden, block_rows=block_rows))[0], n=20
            )
        entry["new_chunk_ms"] = entry["new_us"] * LAYERS_PER_CHUNK / 1e3
        entry["torch_chunk_ms"] = entry["torch_us"] * LAYERS_PER_CHUNK / 1e3
        record("router_timing", layer=label, phase="prefill", rows=rows, **entry)


def _non_finite_rows(layer, rows=64):
    """Finite FFN inputs with three planted non-finite rows: all NaN, all +inf (NaN logits: inf * w of both
    signs), and a row with a few NaN dimensions. Returns (hidden, bad row indices)."""
    hidden = hidden_rows(layer, rows, seed=21)
    bad = [3, 17, 40]
    hidden[bad[0]] = float("nan")
    hidden[bad[1]] = float("inf")
    hidden[bad[2], :: DIM // 8] = float("nan")
    return hidden, bad


def _selection_check(indices, experts, topk):
    """What the expert exchange needs of a selection: indices in [0, experts), so every owner rank exists at
    EP 2/4/8 (owner = index // experts_per_rank), and k distinct experts per row."""
    owners = {ep: int((indices.long() // (experts // ep)).max()) for ep in (2, 4, 8)}
    return {"index_min": int(indices.min()), "index_max": int(indices.max()), "max_owner_by_ep": owners,
            "distinct_experts": all(len(set(row)) == topk for row in indices.tolist()),
            "ok": 0 <= int(indices.min()) and int(indices.max()) < experts
            and all(owner < ep for ep, owner in owners.items())
            and all(len(set(row)) == topk for row in indices.tolist())}


@pytest.mark.parametrize("label", ["L20", f"dspark{DSPARK}"])
def test_non_finite_rows_select_inside_the_expert_range(routers, label):
    """A diverged row must select k distinct experts below the expert count (an index >= experts names an
    expert-parallel owner rank that does not exist); finite rows of the same call keep their bits."""
    layer = routers[label]
    hidden, bad = _non_finite_rows(layer)
    experts = layer.weight.shape[0]
    weights, indices = route(layer, hidden)
    finite = [row for row in range(hidden.shape[0]) if row not in bad]
    finite_equal = bool(same_rows((weights[finite], indices[finite]), route(layer, hidden[finite])).all())
    check = _selection_check(indices, experts, layer.topk)
    record("router_non_finite_rows", layer=label, experts=experts, bad_rows=bad,
           bad_row_indices=indices[bad].tolist(), finite_rows_bit_equal=finite_equal, **check)
    assert check["ok"] and finite_equal, check



try:  # the pre-guard select kernel, a test-side mutation for the negative control below
    import triton
    import triton.language as tl

    from resin_models_cuda.deepseek_v41.router import gdc_launch_dependents, gdc_wait, libdevice
except ImportError:  # collected without Triton or the model package: the sm90 tests skip
    triton = None

if triton is not None:

    @triton.jit(do_not_specialize=["rows", "image_token_id"])
    def _unguarded_select(chunk_ptr, bias_ptr, image_bias_ptr, ids_ptr, weights_ptr, indices_ptr, scores_ptr,
                          rows, experts, image_token_id, temperature, route_scale, CHUNKS: tl.constexpr,
                          E_P2: tl.constexpr, TOPK: tl.constexpr, TOPK_P2: tl.constexpr, NORMALIZE: tl.constexpr,
                          IMAGE: tl.constexpr, SCORES: tl.constexpr, PDL: tl.constexpr):
        """router._router_select before the non-finite guard: argmax over the biased scores with the padded
        lanes at -inf; NaN is unordered."""
        row = tl.program_id(0).to(tl.int64)
        e = tl.arange(0, E_P2)
        emask = e < experts
        bias = tl.load(bias_ptr + e, mask=emask, other=0.0)
        if PDL:
            gdc_wait()
        if IMAGE:
            image = tl.load(ids_ptr + row) == image_token_id
            bias = tl.where(image, tl.load(image_bias_ptr + e, mask=emask, other=0.0), bias)
        logits = tl.load(chunk_ptr + row * experts + e, mask=emask, other=0.0)
        for c in tl.static_range(1, CHUNKS):
            logits += tl.load(chunk_ptr + (c * rows + row) * experts + e, mask=emask, other=0.0)
        if PDL:
            gdc_launch_dependents()
        logits = tl.div_rn(logits, temperature)
        soft = tl.where(logits > 20.0, logits, libdevice.log1p(libdevice.exp(logits)))
        scores = tl.sqrt_rn(soft)
        biased = tl.where(emask, scores + bias, float("-inf"))
        if SCORES:
            tl.store(scores_ptr + row * experts + e, biased, mask=emask)
        slot = tl.arange(0, TOPK_P2)
        chosen = tl.zeros((TOPK_P2,), dtype=tl.int32)
        chosen_w = tl.zeros((TOPK_P2,), dtype=tl.float32)
        for t in tl.static_range(TOPK):
            best = tl.argmax(biased, axis=0)
            chosen = tl.where(slot == t, best.to(tl.int32), chosen)
            chosen_w = tl.where(slot == t, tl.sum(tl.where(e == best, scores, 0.0), axis=0), chosen_w)
            biased = tl.where(e == best, float("-inf"), biased)
        if NORMALIZE:
            chosen_w = tl.div_rn(chosen_w, tl.sum(chosen_w, axis=0) + 1e-20)
        tl.store(weights_ptr + row * TOPK + slot, chosen_w * route_scale, mask=slot < TOPK)
        tl.store(indices_ptr + row * TOPK + slot, chosen, mask=slot < TOPK)


def test_non_finite_check_fails_on_the_unguarded_kernel(routers, monkeypatch):
    """Negative control: with the select kernel swapped for the pre-guard version (in the test only), the all-NaN
    row's selection fails the check the test above applies."""
    from resin_models_cuda.deepseek_v41 import router

    layer = routers["L20"]
    hidden, bad = _non_finite_rows(layer)
    experts = layer.weight.shape[0]
    monkeypatch.setattr(router, "_router_select", _unguarded_select)
    _, indices = route(layer, hidden)
    check = _selection_check(indices[bad[:1]], experts, layer.topk)
    record("router_non_finite_negative_control", layer="L20", experts=experts,
           nan_row_indices=indices[bad[0]].tolist(), **check)
    assert not check["ok"], "the unguarded kernel passed the selection check: the check above would be vacuous"
