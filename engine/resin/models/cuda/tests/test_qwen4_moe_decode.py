"""Qwen4's fused MoE decode path (qwen4/moe_decode.py) and the decode chain's PDL launches (qwen4/pdl.py).

CPU: the RESIN_QWEN4_MOE_DECODE and RESIN_QWEN4_DECODE_PDL switches (unknown values are errors), the block's weights
handed to the kernels in their argument order (the shared expert's gate and up projections have the same shape, so
only identity catches a swap), the launcher's input checks, and the PDL contract of every kernel the decode chain
launches with PDL: nothing but a listed weight is read, and nothing is written, before its gdc_wait.

GPU: the three kernels against the engine's reference op (BF16 router and shared expert, torch top-k,
fused_experts_fp8) at the model's shapes; and the decode chain as the engine runs it (hyper-connection -> MoE ->
next hyper-connection, several layers sharing one set of device counters) captured in a CUDA graph with and
without PDL, replayed and compared bit for bit with eager. The H200 timing of the same chain is
kar/bench/qwen4_decode_pdl_check.py.
"""

from __future__ import annotations

import importlib.util
import inspect
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

# Load the modules by path: runs without the engine's native build.
_ROOT = Path(__file__).resolve().parents[1] / "resin_models_cuda" / "qwen4"


def _load(name: str):
    spec = importlib.util.spec_from_file_location(f"qwen4_{name}_under_test", _ROOT / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


moe_decode_ops = _load("moe_decode")
hyper_ops = _load("hyper")
qsa_decode_ops = _load("qsa_decode")
pdl_switch = _load("pdl")


def test_decode_mode_switch(monkeypatch):
    monkeypatch.delenv(moe_decode_ops.MODE_ENV, raising=False)
    assert moe_decode_ops.decode_mode() == "reference"
    monkeypatch.setenv(moe_decode_ops.MODE_ENV, "fused")
    assert moe_decode_ops.decode_mode() == "fused"
    monkeypatch.setenv(moe_decode_ops.MODE_ENV, "Fused")
    with pytest.raises(ValueError, match="RESIN_QWEN4_MOE_DECODE"):
        moe_decode_ops.decode_mode()


def test_pdl_switch(monkeypatch):
    monkeypatch.delenv(pdl_switch.ENV, raising=False)
    assert pdl_switch.decode_pdl() is False
    monkeypatch.setenv(pdl_switch.ENV, "1")
    assert pdl_switch.decode_pdl() is True
    monkeypatch.setenv(pdl_switch.ENV, "0")
    assert pdl_switch.decode_pdl() is False
    monkeypatch.setenv(pdl_switch.ENV, "on")
    with pytest.raises(ValueError, match="RESIN_QWEN4_DECODE_PDL"):
        pdl_switch.decode_pdl()


_MEMORY_OP = re.compile(r"tl\.(load|store|atomic_\w+)\(\s*([A-Za-z_]\w*)")


def _pdl_violations(module) -> list[str]:
    """Every way a PDL kernel of ``module`` breaks the contract of qwen4/pdl.py, as messages."""
    problems = []
    kernels = {
        name: value
        for name, value in vars(module).items()
        if name.startswith("_") and name.endswith("_kernel") and hasattr(value, "fn")
    }
    for name, kernel in kernels.items():
        if "gdc_" in inspect.getsource(kernel.fn) and name not in module.PDL_KERNELS:
            problems.append(f"{name} uses gdc_* but is not listed in PDL_KERNELS")
    for name, allowed in module.PDL_KERNELS.items():
        if name not in kernels:
            problems.append(f"PDL_KERNELS names {name}, which is not a kernel of the module")
            continue
        source = inspect.getsource(kernels[name].fn)
        wait = source.find("gdc_wait()")
        if wait < 0:
            problems.append(f"{name} never calls gdc_wait")
            continue
        trigger = source.find("gdc_launch_dependents()")
        if 0 <= trigger < wait:
            problems.append(f"{name} triggers its dependents before its gdc_wait")
        for match in _MEMORY_OP.finditer(source[:wait]):
            op, target = match.groups()
            if op != "load" or target not in allowed:
                problems.append(f"{name}: tl.{op}({target} ...) before gdc_wait")
    return problems


@pytest.mark.parametrize(
    "module", [moe_decode_ops, hyper_ops, qsa_decode_ops], ids=["moe_decode", "hyper", "qsa_decode"]
)
def test_pdl_kernels_wait_before_reading_step_data(module):
    assert module.PDL_KERNELS, "the decode chain launches these kernels with PDL"
    assert _pdl_violations(module) == []


def _weight(tag: float, *shape: int) -> torch.Tensor:
    return torch.full(shape, tag)


def _block():
    linear = lambda tag, *shape: SimpleNamespace(weight=_weight(tag, *shape))  # noqa: E731
    return SimpleNamespace(
        gate=linear(1, 256, 2048),
        shared_expert_gate=linear(2, 1, 2048),
        shared_expert=SimpleNamespace(
            gate_proj=linear(3, 512, 2048), up_proj=linear(4, 512, 2048), down_proj=linear(5, 2048, 512)
        ),
        experts=SimpleNamespace(
            w13=_weight(6, 2, 2), w13_scale=_weight(7, 2), w2=_weight(8, 2, 2), w2_scale=_weight(9, 2)
        ),
    )


def test_block_operands_follow_the_kernel_signature():
    block = _block()
    operands = moe_decode_ops.block_operands(block)
    expected = (
        block.gate.weight,
        block.shared_expert_gate.weight,
        block.shared_expert.gate_proj.weight,
        block.shared_expert.up_proj.weight,
        block.shared_expert.down_proj.weight,
        block.experts.w13,
        block.experts.w13_scale,
        block.experts.w2,
        block.experts.w2_scale,
    )
    assert len(operands) == len(expected) == 9
    for index, (got, want) in enumerate(zip(operands, expected)):
        assert got is want, f"operand {index} is not the block's tensor for that argument"


def _operands(rows: int, device: str = "cpu", seed: int = 0, pool: int = 256):
    """``pool`` < 256 draws every row's 8 experts from the first ``pool`` experts: skewed routing where an expert
    takes more than one 16-route work item."""
    g = torch.Generator(device=device).manual_seed(seed)

    def randn(*shape, std=1.0):
        return torch.randn(shape, generator=g, device=device) * std

    def fp8(*shape):
        return randn(*shape, std=64.0).clamp(-448, 448).to(torch.float8_e4m3fn)

    def scale(*shape):
        return torch.rand(shape, generator=g, device=device) * 1.5e-4 + 2.5e-4

    # Orthonormal router rows and hidden rows built along them: the logits are the planted values (up to BF16
    # rounding), with a >= 1.5 gap below each row's 8 chosen experts, so no route can flip on accumulation order.
    q, _ = torch.linalg.qr(randn(2048, 256).double())
    chosen = torch.rand(rows, pool, generator=g, device=device).argsort(-1)[:, :8]
    logits = (randn(rows, 256, std=0.3) - 1.0).clamp(max=-0.5).double()
    logits.scatter_(1, chosen, 1.0 + torch.rand(rows, 8, generator=g, device=device).double())
    noise = randn(rows, 2048).double()
    hidden = logits @ q.T + noise - (noise @ q) @ q.T
    return (
        hidden.bfloat16(),
        q.T.contiguous().bfloat16(),
        randn(1, 2048, std=0.022).bfloat16(),
        randn(512, 2048, std=0.022).bfloat16(),
        randn(512, 2048, std=0.022).bfloat16(),
        randn(2048, 512, std=0.044).bfloat16(),
        fp8(256, 1024, 2048),
        scale(256, 8, 16),
        fp8(256, 2048, 512),
        scale(256, 16, 4),
    )


def test_tile_rows_is_the_smallest_tile_that_holds_the_block():
    # Every block of 1..16 rows keeps the 16-row tile it ran before the taller tiles; a speculative verify of
    # 8 or 16 sequences x 3 tokens (24 / 48 rows) runs the 32- / 64-row tile, not the reference path.
    assert moe_decode_ops.MAX_DECODE_ROWS == 64
    expected = {rows: 16 for rows in range(1, 17)}
    expected.update({rows: 32 for rows in range(17, 33)})
    expected.update({rows: 64 for rows in range(33, 65)})
    assert {rows: moe_decode_ops.tile_rows(rows) for rows in range(1, 65)} == expected
    for rows in (0, 65, 128):
        with pytest.raises(ValueError, match="rows"):
            moe_decode_ops.tile_rows(rows)
    assert set(moe_decode_ops.COMBINE_ROWS_BY_TILE) == set(moe_decode_ops.TILE_ROWS)
    for tile, chunk in moe_decode_ops.COMBINE_ROWS_BY_TILE.items():
        assert tile % chunk == 0, "the w2 combine walks a tile in whole chunks"
        assert tile % moe_decode_ops.EXPERT_TILE_ROWS == 0, "an expert's routes split into whole 16-route items"
    # <= 16 rows: one item per live expert and one combine chunk, the 16-row kernels.
    assert moe_decode_ops.EXPERT_TILE_ROWS == moe_decode_ops.TILE_ROWS[0] == moe_decode_ops.COMBINE_ROWS_BY_TILE[16]


def _adversarial_counts(rows: int) -> list[int]:
    """Per-expert route counts that maximize the work items: every expert one route while routes last, then 16 more
    routes at a time to experts with room (each token picks an expert at most once: count <= rows), then the rest
    anywhere there is room."""
    experts, tile = 256, moe_decode_ops.EXPERT_TILE_ROWS
    left = rows * 8
    counts = [0] * experts
    for e in range(min(experts, left)):
        counts[e], left = 1, left - 1
    for e in range(experts):
        while left >= tile and counts[e] + tile <= rows:
            counts[e], left = counts[e] + tile, left - tile
    for e in range(experts):
        take = min(left, rows - counts[e])
        counts[e], left = counts[e] + take, left - take
    assert left == 0 and sum(counts) == rows * 8 and max(counts) <= rows
    return counts


def test_work_item_tables_hold_every_routing():
    """The item tables and the w13/w2 grids are sized by max_work_items: a routing with more items than that writes
    past the tables on the GPU. Checked against the adversarial routing at every row count and 200 random ones."""
    tile = moe_decode_ops.EXPERT_TILE_ROWS
    generator = torch.Generator().manual_seed(0)
    for rows in range(1, moe_decode_ops.MAX_DECODE_ROWS + 1):
        bound = moe_decode_ops.max_work_items(rows)
        worst = sum(-(-count // tile) for count in _adversarial_counts(rows))
        assert worst <= bound, f"{rows} rows: {worst} work items > table length {bound}"
        if rows <= 16:  # one item per live expert: the 16-row kernel's grids
            assert bound == min(rows * 8, 256)
        for _ in range(200 if rows in (24, 48, 64) else 0):
            pool = int(torch.randint(8, 257, (1,), generator=generator))
            chosen = torch.rand(rows, pool, generator=generator).argsort(-1)[:, :8]
            counts = torch.bincount(chosen.reshape(-1), minlength=256)
            assert int((-(-counts // tile)).sum()) <= bound


def test_launcher_rejects_bad_inputs():
    bf16, fp8 = torch.bfloat16, torch.float8_e4m3fn
    shapes = [((2, 2048), bf16), ((256, 2048), bf16), ((1, 2048), bf16), ((512, 2048), bf16), ((512, 2048), bf16),
              ((2048, 512), bf16), ((256, 1024, 2048), fp8), ((256, 8, 16), torch.float32),
              ((256, 2048, 512), fp8), ((256, 16, 4), torch.float32)]
    good = [torch.empty(shape, dtype=dtype) for shape, dtype in shapes]
    too_many = [torch.zeros(moe_decode_ops.MAX_DECODE_ROWS + 1, 2048, dtype=torch.bfloat16), *good[1:]]
    with pytest.raises(ValueError, match="rows"):
        moe_decode_ops.moe_decode(*too_many)
    none = [torch.zeros(0, 2048, dtype=torch.bfloat16), *good[1:]]
    with pytest.raises(ValueError, match="rows"):
        moe_decode_ops.moe_decode(*none)
    swapped = [*good[:3], good[5], good[4], good[3], *good[6:]]       # shared down where gate goes
    with pytest.raises(ValueError, match="sh_gate_w"):
        moe_decode_ops.moe_decode(*swapped)
    wrong_dtype = [*good[:6], good[6].float(), *good[7:]]
    with pytest.raises(ValueError, match="w13"):
        moe_decode_ops.moe_decode(*wrong_dtype)


def _engine_reference(hidden, gate_w, shared_gate_w, sh_gate_w, sh_up_w, sh_down_w, w13, w13_scale, w2, w2_scale):
    """Qwen4SparseMoeBlock.forward's reference path, op for op."""
    moe = _load("moe")
    shared = torch.sigmoid(F.linear(hidden, shared_gate_w)) * F.linear(
        F.silu(F.linear(hidden, sh_gate_w)) * F.linear(hidden, sh_up_w), sh_down_w
    )
    probabilities = torch.softmax(F.linear(hidden, gate_w), dim=-1, dtype=torch.float32)
    weights, ids = torch.topk(probabilities, 8, dim=-1)
    weights = weights / weights.sum(-1, keepdim=True)
    return moe.fused_experts_fp8(hidden, w13, w13_scale, w2, w2_scale, weights, ids) + shared


_GPU = pytest.mark.skipif(not torch.cuda.is_available(), reason="Triton kernels need a GPU")


@_GPU
@pytest.mark.parametrize(
    "rows, pool",
    [(1, 256), (3, 256), (8, 256), (16, 256), (17, 256), (24, 256), (32, 256), (33, 256), (48, 256), (64, 256),
     (16, 8), (24, 10), (48, 12), (64, 8)],
)
def test_matches_engine_reference_on_gpu(rows, pool):
    operands = _operands(rows, "cuda", seed=rows, pool=pool)
    counters = moe_decode_ops.counters_for("cuda")
    fused = moe_decode_ops.moe_decode(*operands, counters=counters)
    again = moe_decode_ops.moe_decode(*operands, counters=counters)
    reference = _engine_reference(*operands)
    assert torch.equal(fused, again), "not deterministic"
    assert int(counters.abs().sum()) == 0, "counters not reset"
    # Same roundings as the reference; differences are last-bit reorderings (H200: <= 5e-4 at |out| ~ 0.3): within
    # 4e-3, or one BF16 ulp of the reference where that is larger.
    bound = (reference.float().abs() * 2.0**-7).clamp(min=4e-3)
    assert bool(((fused.float() - reference.float()).abs() <= bound).all())


def hyper_weights(layers: int, device: str, seed: int = 7):
    """Per layer (norm weight, [down; inject] projection, up weight) at Qwen4's HC shapes (4 x 2048, rank 256)."""
    g = torch.Generator(device=device).manual_seed(seed)

    def randn(*shape, std):
        return (torch.randn(shape, generator=g, device=device) * std).bfloat16()

    return [
        (randn(4 * 2048, std=0.1), randn(256 + 4, 4 * 2048, std=0.011), randn(4 * 2048, 256, std=0.06))
        for _ in range(layers)
    ]


def decode_chain(moe_ops, hyper_state, hc, experts, counters, pdl):
    """The engine's decode order for each layer's MLP half: HC (inject + norm, GEMM, mix) -> MoE, with the block's
    output carried as ``pending`` into the next layer's HC; a last HC folds in the final pending output."""
    pending = None
    for norm_weight, projection, up_weight in hc:
        hyper_state, mixed, logits = hyper_ops.hyper_decode(
            hyper_state, pending, norm_weight=norm_weight, eps=1e-6, streams=4, projection=projection,
            up_weight=up_weight, pdl=pdl,
        )
        pending = (moe_ops.moe_decode(mixed, *experts, counters=counters, pdl=pdl), logits)
    final_norm, final_projection, final_up = hc[0]
    return hyper_ops.hyper_decode(
        hyper_state, pending, norm_weight=final_norm, eps=1e-6, streams=4, projection=final_projection,
        up_weight=final_up, pdl=pdl,
    )


def chain_mismatches(moe_ops, rows: int, layers: int = 3, replays: int = 3) -> list[str]:
    """Run ``decode_chain`` eagerly without PDL, eagerly with PDL and as CUDA-graph replays (with and without PDL);
    return every way the results differ bit for bit, or the shared counters are left non-zero."""
    experts = _operands(rows, "cuda", seed=100 + rows)[1:]
    hc = hyper_weights(layers, "cuda")
    hyper_state = (torch.randn(rows, 4 * 2048, device="cuda") * 0.5).bfloat16()
    counters = moe_ops.counters_for("cuda")
    problems = []
    eager = decode_chain(moe_ops, hyper_state, hc, experts, counters, pdl=False)
    for pdl in (False, True):
        again = decode_chain(moe_ops, hyper_state, hc, experts, counters, pdl=pdl)
        if not all(torch.equal(a, b) for a, b in zip(eager[:2], again[:2])):
            problems.append(f"eager pdl={pdl} differs from the first eager run")
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.stream(stream):
            decode_chain(moe_ops, hyper_state, hc, experts, counters, pdl=pdl)
            with torch.cuda.graph(graph, stream=stream):
                captured = decode_chain(moe_ops, hyper_state, hc, experts, counters, pdl=pdl)
        torch.cuda.current_stream().wait_stream(stream)
        for replay in range(replays):
            for tensor in captured[:2]:
                tensor.fill_(float("nan"))
            graph.replay()
            torch.cuda.synchronize()
            if not all(torch.equal(a, b) for a, b in zip(eager[:2], captured[:2])):
                problems.append(f"graph pdl={pdl} replay {replay} differs from eager")
        if int(counters.abs().sum()):
            problems.append(f"counters not zero after graph pdl={pdl}")
        del graph
    return problems


@_GPU
@pytest.mark.parametrize("rows", [1, 8, 16, 24, 48])
def test_decode_chain_graph_with_pdl_matches_eager(rows):
    assert chain_mismatches(moe_decode_ops, rows) == []
