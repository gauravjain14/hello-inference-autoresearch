"""Representative expert arithmetic, routing, ownership and graph regressions."""

from types import SimpleNamespace

import pytest
import torch
from _inkling2_expert_reference import expert_reference, make_experts, nvfp4_reference

from resin import Parallelism
from resin.backend.topology import RankGroup
from resin_models_cuda import humming_moe
from resin_models_cuda.inkling2.expert_arithmetic import (
    resolve_backend,
    select_arithmetic,
)
from resin_models_cuda.inkling2.experts import Inkling2Experts
from resin_models_cuda.inkling2.model import SparseMlp

CAPABILITY = torch.cuda.get_device_capability() if torch.cuda.is_available() else (0, 0)
BLACKWELL = pytest.mark.skipif(
    CAPABILITY[0] < 10, reason="requires Blackwell packed expert arithmetic"
)
HOPPER_HUMMING = pytest.mark.skipif(
    CAPABILITY[0] != 9 or not humming_moe.importable(),
    reason="requires Hopper and the Humming package",
)
PACKED = pytest.mark.skipif(
    not (CAPABILITY[0] >= 10 or (CAPABILITY[0] == 9 and humming_moe.importable())),
    reason="requires Blackwell, or Hopper with Humming",
)
# Approximate tanh/sigmoid before BF16 rounding can move one BF16 step.
TOLERANCE = {"atol": 2**-8, "rtol": 0.015}


def config():
    return SimpleNamespace(
        hidden_size=16,
        intermediate_size=16,
        num_routed_experts=8,
        mlp_gate_softcap=4.0,
        mlp_up_softcap=25.0,
        experts_per_token=8,
        route_scale=1.0,
    )


def test_router_bound_is_local_to_distinct_top_k(monkeypatch):
    mlp = SparseMlp(config(), precision=None, parallel_groups=None)
    with torch.no_grad():
        mlp.gate.weight.zero_()
        mlp.gate_bias.zero_()
    observed = []

    def local(hidden, ids, weights, *, max_rows_per_expert=None):
        observed.append((ids.clone(), max_rows_per_expert))
        return hidden.float()

    monkeypatch.setattr(mlp.experts, "_local", local)
    for rows in (1, 33):
        mlp(torch.randn(1, rows, 16).bfloat16())
        ids, bound = observed[-1]
        assert bound == rows
        assert all(row.unique().numel() == 8 for row in ids)
        assert int(torch.bincount(ids.flatten()).max()) == rows

    hidden, ids, weights = (
        torch.zeros(8, 16),
        torch.zeros(8, 8).long(),
        torch.ones(8, 8),
    )
    mlp.experts(hidden, ids, weights)
    assert observed[-1][1] is None  # Generic repeated IDs have no top-k proof.
    monkeypatch.setattr(
        mlp.experts, "dispatch", lambda *args: mlp.experts._local(*args)
    )
    mlp.experts(hidden, ids, weights, max_rows_per_expert=8)
    assert observed[-1][1] is None  # Transport cannot retain a source-local bound.


def test_parallel_ownership_and_replicated_attention_bypass():
    for topology, bypass in (
        (Parallelism(world_size=2, attn_tp=2, ep=2), True),
        (Parallelism(world_size=2, attn_dp=2, ep=2), False),
    ):
        for rank in range(2):
            groups = {
                name: RankGroup(ranks, object(), ranks.index(rank))
                for name, partitions in topology.partitions().items()
                for ranks in partitions
                if rank in ranks
            }
            module = Inkling2Experts(
                config(),
                parallel_groups=SimpleNamespace(
                    **groups, device_domain=groups["domain"]
                ),
            )
            assert (module.expert_start, module.expert_count) == (rank * 4, 4)
            assert (module.replicated_ep is not None) == bypass
            assert (module.dispatch is None) == bypass


@BLACKWELL
@pytest.mark.parametrize("mode,width", [("nvfp4", 256), ("mxfp8", 2304)])
def test_native_quantization_matches_independent_reference(mode, width):
    from resin_models_cuda.inkling2.expert_quantization import quantize

    torch.manual_seed(9 if mode == "nvfp4" else 21)
    x = torch.randn(17, width, device="cuda", dtype=torch.bfloat16)
    x[0, : 16 if mode == "nvfp4" else 32] = 0
    if mode == "nvfp4":
        x[-1, -1] = 30
    actual = quantize(x, mode)
    if mode == "nvfp4":
        expected = nvfp4_reference(x)
    else:
        blocks = x.float().reshape(17, -1, 32)
        exponent = torch.ceil(torch.log2(blocks.abs().amax(-1) * (1.0 / 448.0))).clamp(
            -127, 127
        )
        scales = (exponent + 127).to(torch.uint8)
        values = (
            (blocks * torch.exp2(-exponent)[..., None])
            .clamp(-448, 448)
            .to(torch.float8_e4m3fn)
            .reshape_as(x)
        )
        expected = values, scales, None
    for value, reference in zip(actual, expected, strict=True):
        if reference is None:
            assert value is None
        else:
            torch.testing.assert_close(value.float(), reference.float(), atol=0, rtol=0)


@PACKED
@pytest.mark.parametrize("mode", ["nvfp4", "mxfp8"])
def test_experts_match_reference_and_changed_input_graph(mode):
    torch.manual_seed(8)
    module = make_experts(mode)
    hidden = torch.randn(17, 256, device="cuda", dtype=torch.bfloat16)
    ids = torch.randint(0, 4, (17, 3), device="cuda")
    weights = torch.rand(17, 3, device="cuda") * 2
    actual = module(hidden, ids, weights)
    assert actual.dtype == torch.float32
    torch.testing.assert_close(
        actual, expert_reference(module, hidden, ids, weights), **TOLERANCE
    )
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            module(hidden, ids, weights)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        replayed = module(hidden, ids, weights)
    hidden.normal_()
    ids.fill_(2)
    weights.uniform_(0.1, 2)
    graph.replay()
    torch.testing.assert_close(replayed, module(hidden, ids, weights), atol=0, rtol=0)
    assert module(hidden[:0], ids[:0], weights[:0]).shape == (0, 256)


@BLACKWELL
@pytest.mark.parametrize("rows", [8, 513])
@torch.inference_mode()
def test_native_adapter_matches_generic_for_changed_routes(monkeypatch, rows):
    from resin_models_cuda.inkling2 import expert_kernels, expert_native

    torch.manual_seed(75)
    module = make_experts("nvfp4")
    hidden = torch.randn(rows, 256, device="cuda").bfloat16()
    ids = torch.randint(8, (rows, 8), device="cuda")
    weights = torch.rand(rows, 8, device="cuda")
    assert expert_native.supports(module, hidden, ids, weights)
    monkeypatch.setattr(expert_native, "supports", lambda *args: False)
    expected = expert_kernels.local_experts(module, hidden, ids, weights)
    actual = expert_native.local_experts(module, hidden, ids, weights)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    for _ in range(3):
        expert_native.local_experts(module, hidden, ids, weights)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        replayed = expert_native.local_experts(module, hidden, ids, weights)
    for expert in (2, 7):  # Owned repeats, then an entirely unowned batch.
        hidden.normal_()
        weights.uniform_()
        ids.fill_(expert)
        graph.replay()
        expected = expert_kernels.local_experts(module, hidden, ids, weights)
        torch.testing.assert_close(replayed, expected, atol=0, rtol=0)


def test_backend_selection_follows_compute_capability():
    hopper, blackwell = (9, 0), (10, 0)
    assert select_arithmetic(hopper, "humming").activations == "bf16"
    for backend in ("triton", "cute-dsl"):
        assert select_arithmetic(blackwell, backend).activations == "quantized"
        with pytest.raises(ValueError, match="use humming"):
            select_arithmetic(hopper, backend)
    with pytest.raises(ValueError, match="use triton or cute-dsl"):
        select_arithmetic(blackwell, "humming")
    with pytest.raises(ValueError, match="require Hopper"):
        select_arithmetic((8, 9), "humming")
    with pytest.raises(ValueError, match="unsupported"):
        select_arithmetic(hopper, "marlin")
    with pytest.raises(ValueError, match="unsupported"):
        Inkling2Experts(config(), expert_backend="marlin")
    # A preset written for one generation lands on the other's own backend.
    assert resolve_backend(hopper, "cute-dsl") == "humming"
    assert resolve_backend(hopper, "humming") == "humming"
    assert resolve_backend(blackwell, "humming") == "triton"
    assert resolve_backend(blackwell, "cute-dsl") == "cute-dsl"
    with pytest.raises(ValueError, match="unsupported"):
        resolve_backend(hopper, "marlin")
    with pytest.raises(ValueError, match="require Hopper"):
        resolve_backend((8, 0), "triton")


def _routes(tokens, *, experts, top_k=3, seed=0):
    """Hidden rows, distinct expert ids drawn from `experts`, and route weights."""
    generator = torch.Generator(device="cuda").manual_seed(seed)
    hidden = torch.randn(tokens, 256, device="cuda", generator=generator).bfloat16()
    pool = torch.tensor(experts, device="cuda")
    order = torch.rand(tokens, len(experts), device="cuda", generator=generator)
    ids = pool[order.argsort(-1)[:, :top_k]]
    weights = torch.rand(tokens, top_k, device="cuda", generator=generator) * 2
    return hidden, ids, weights


def _assert_matches_reference(module, hidden, ids, weights):
    """Bounds that follow from the arithmetic, not from one seed.

    The kernels and the reference differ only in FP32 accumulation order and in
    approximate tanh/sigmoid, so a route's BF16 rounding (or an activation's)
    can move by one step. Each element may therefore differ by one BF16 step
    of the token's largest route output per route; the whole output must agree
    to a relative L2 error below one BF16 step.
    """
    actual = module(hidden, ids, weights)
    expected, route_scale = expert_reference(
        module, hidden, ids, weights, route_scale=True
    )
    error = (actual - expected).abs()
    relative_l2 = (error.norm() / expected.norm().clamp_min(1e-30)).item()
    print(
        f"{module.precision['w13']} rows={hidden.shape[0]} "
        f"max_abs={error.max().item():.3e} mean_abs={error.mean().item():.3e} "
        f"rel_l2={relative_l2:.3e} max_ref={expected.abs().max().item():.3e}"
    )
    bound = ids.shape[1] * 2**-8 * route_scale[:, None] + 2**-8
    excess = (error - bound).max().item()
    assert excess <= 0, f"error exceeds its bound by {excess:.3e}"
    assert relative_l2 <= 2**-8, f"relative L2 error {relative_l2:.3e}"


@HOPPER_HUMMING
@pytest.mark.parametrize("mode", ["nvfp4", "mxfp8"])
@pytest.mark.parametrize("tokens", [1, 8, 128, 700])
@pytest.mark.parametrize("experts", [(0, 1, 2, 3), (1, 3)], ids=["all", "two-empty"])
@torch.inference_mode()
def test_humming_experts_match_reference(mode, tokens, experts):
    """W4A16 / W8A16 against the reference, including experts with no rows."""
    torch.manual_seed(31)
    module = make_experts(mode, varied_scales=True)
    assert module.arithmetic.activations == "bf16"
    top_k = 2 if len(experts) == 2 else 3
    hidden, ids, weights = _routes(tokens, experts=experts, top_k=top_k, seed=tokens)
    _assert_matches_reference(module, hidden, ids, weights)
    assert module(hidden[:0], ids[:0], weights[:0]).shape == (0, 256)


@HOPPER_HUMMING
@pytest.mark.parametrize("mode", ["nvfp4", "mxfp8"])
@torch.inference_mode()
def test_humming_batch_invariant_tiles_are_batch_invariant(mode):
    torch.manual_seed(5)
    module = make_experts(mode, varied_scales=True, batch_invariant=True)
    hidden, ids, weights = _routes(128, experts=(0, 1, 2, 3), seed=5)
    batch = module(hidden, ids, weights)
    torch.testing.assert_close(module(hidden, ids, weights), batch, atol=0, rtol=0)
    for rows in (1, 8, 33):
        alone = module(hidden[:rows], ids[:rows], weights[:rows])
        torch.testing.assert_close(alone, batch[:rows], atol=0, rtol=0)


def _transposed_scales(scale):
    """Row-major block scales read as if stored column-major: a wrong stride."""
    experts, rows, groups = scale.shape
    return scale.reshape(experts, groups, rows).transpose(1, 2).contiguous()


def _next_row_scales(scale):
    """Each row reads the next row's block scales: an off-by-one row stride."""
    return scale.roll(-1, dims=1).contiguous()


def _swapped_nibbles(weight):
    """FP4 pairs with the odd element in the low nibble."""
    return (weight >> 4) | (weight << 4)


@HOPPER_HUMMING
@pytest.mark.parametrize(
    "mode,tensor,corrupt",
    [
        ("nvfp4", "w13_weight_scale", _transposed_scales),
        ("nvfp4", "w2_weight_scale", _next_row_scales),
        ("nvfp4", "w13_weight", _swapped_nibbles),
        ("mxfp8", "w13_weight_scale", _transposed_scales),
        ("mxfp8", "w2_weight_scale", _next_row_scales),
    ],
)
@torch.inference_mode()
def test_reference_comparison_catches_layout_errors(mode, tensor, corrupt):
    """Negative control: a misread scale or nibble layout must fail the check."""
    torch.manual_seed(13)
    module = make_experts(mode, varied_scales=True, prepare=False)
    data = getattr(module, tensor)
    data.copy_(corrupt(data.view(torch.uint8)).view(data.dtype))
    module.prepare()
    hidden, ids, weights = _routes(8, experts=(0, 1, 2, 3), seed=13)
    with pytest.raises(AssertionError):
        _assert_matches_reference(module, hidden, ids, weights)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize(
    "rows,block", [(1, 8), (8, 8), (64, 8), (64, 24), (128, 40)]
)
@pytest.mark.parametrize("owned", [(0, 128), (64, 64)], ids=["all", "half"])
def test_small_alignment_matches_the_three_step_alignment(
    monkeypatch, rows, block, owned
):
    from resin_models_cuda import humming_moe

    start, count = owned
    # Id 128 is an unselected slot: it must be ignored.
    ids = torch.stack(
        [torch.randperm(129, device="cuda")[:8] for _ in range(rows)]
    ).int()
    expert_map = humming_moe.local_expert_map(128, start, count, "cuda")
    call = (ids.contiguous(), block, 128, expert_map, count)
    small = [value.cpu() for value in humming_moe.moe_align_block_size(*call)]
    monkeypatch.setattr(humming_moe, "SMALL_ALIGNMENT_ROUTES", 0)
    wide = [value.cpu() for value in humming_moe.moe_align_block_size(*call)]
    assert small[2].item() == wide[2].item()
    assert torch.equal(small[1], wide[1])
    assert small[0].shape == wide[0].shape
    # The order of routes inside an expert is free; padding comes last.
    blocks = small[2].item() // block
    for expert in range(count):
        mine = (wide[1][:blocks] == expert).nonzero().flatten()
        rows_small = small[0].view(-1)[: blocks * block].view(-1, block)[mine].flatten()
        rows_wide = wide[0].view(-1)[: blocks * block].view(-1, block)[mine].flatten()
        assert torch.equal(rows_small.sort().values, rows_wide.sort().values)
        pad = rows_small == ids.numel()
        assert torch.equal(pad, pad.sort().values)
    assert (small[0][blocks * block :] == ids.numel()).all()


CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


def _gate_up(routes, intermediate, seed):
    """Interleaved (gate, up) BF16 rows: wide normal values, values past both caps, signed zeros and tiny values."""
    generator = torch.Generator(device="cuda").manual_seed(seed)
    gate_up = (torch.randn(routes, 2 * intermediate, device="cuda", generator=generator) * 6).bfloat16()
    special = torch.tensor(
        [0.0, -0.0, 1e-30, -1e-30, 3.99, 4.01, -60.0, 60.0, 24.9, 25.1, -300.0, 300.0],
        device="cuda",
    ).bfloat16()
    gate_up[:, : special.numel()] = special
    return gate_up


@CUDA
@pytest.mark.parametrize(
    "routes,intermediate", [(1, 1152), (37, 1152), (65536, 1152), (19, 128), (9, 384)]
)
@torch.inference_mode()
def test_paired_activation_is_bit_identical(monkeypatch, routes, intermediate):
    """RESIN_KF_INKLING_ACTIVATE=1 reads (gate, up) as one word, several routes per program: the same bits as the
    per-route kernel, rows of other ranks' experts left untouched by both. 65,536 routes is 8,192 tokens x top 8."""
    from resin_models_cuda.inkling2 import expert_humming

    gate_up = _gate_up(routes, intermediate, seed=routes)
    generator = torch.Generator(device="cuda").manual_seed(routes + 1)
    ids = torch.randint(0, 8, (routes,), device="cuda", dtype=torch.int32, generator=generator)
    weights = torch.rand(routes, device="cuda", generator=generator) * 2
    outs = {}
    for flag in ("0", "1"):
        monkeypatch.setenv(expert_humming.PAIRED_ACTIVATE, flag)
        out = torch.full((routes, intermediate), float("nan"), device="cuda").bfloat16()
        expert_humming.activate_routes(gate_up, ids, weights, out, 2, 4, 4.0, 25.0)
        outs[flag] = out
    assert torch.equal(outs["0"].view(torch.int16), outs["1"].view(torch.int16))
    local = (ids >= 2) & (ids < 6)
    assert torch.isnan(outs["1"][~local].float()).all()
    # Against FP32 arithmetic: exact sigmoid and tanh, then one BF16 rounding.
    gate, up = gate_up[local].float()[:, 0::2], gate_up[local].float()[:, 1::2]
    expected = (4.0 * torch.tanh(gate / 4.0)) * torch.sigmoid(gate) * (25.0 * torch.tanh(up / 25.0))
    expected = expected * weights[local, None]
    torch.testing.assert_close(outs["1"][local].float(), expected.bfloat16().float(), **TOLERANCE)


@HOPPER_HUMMING
@pytest.mark.parametrize("mode", ["nvfp4", "mxfp8"])
@torch.inference_mode()
def test_humming_experts_paired_activation_same_bits(monkeypatch, mode):
    """The whole Humming expert path gives the same bits with the paired activation as without."""
    from resin_models_cuda.inkling2 import expert_humming

    torch.manual_seed(13)
    module = make_experts(mode, varied_scales=True)
    hidden, ids, weights = _routes(300, experts=(0, 1, 2, 3), seed=13)
    outs = {}
    for flag in ("0", "1"):
        monkeypatch.setenv(expert_humming.PAIRED_ACTIVATE, flag)
        outs[flag] = module(hidden, ids, weights)
    assert torch.equal(outs["0"], outs["1"])
    _assert_matches_reference(module, hidden, ids, weights)
