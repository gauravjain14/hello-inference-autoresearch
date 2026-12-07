"""Split-KV QSA decode attention (resin_models_cuda/qwen4/qsa_decode.py) against the gathered-token math.

The reference lists each row's tokens as FlashInfer's page list does (indexing.sparse_pages): the first
min(complete, top) selected blocks, then the tail block's (position + 1) % 4 tokens; gathers their keys and values
through the KV units of a layer that is not layer 0; attends in FP32 and multiplies by sigmoid(gate) as the model
does (attention.sigmoid_gate). Rows cover: a tail only (position 2, so the second split is empty), selected blocks
plus a tail, no tail (position + 1 a multiple of 4), a dense row (complete <= top) and sparse rows (complete > top,
ids past the count are bogus and must never be read). The gate is the strided half of the q projection, as in the
model.

On a CPU-only host the kernels run in Triton's interpreter on FP32 tensors (the interpreter does not read BF16
values correctly), which must be on before Triton is imported. With CUDA: BF16 against the reference, and a CUDA
graph replay bit-identical to the eager call.
"""

import importlib.util
import os
import sys
from pathlib import Path

import pytest
import torch

CUDA = torch.cuda.is_available()
if not CUDA and "triton" not in sys.modules:
    os.environ.setdefault("TRITON_INTERPRET", "1")
pytest.importorskip("triton.language")
INTERPRET = os.environ.get("TRITON_INTERPRET") == "1"
DEVICE = "cuda" if CUDA and not INTERPRET else "cpu"
DTYPE = torch.bfloat16 if DEVICE == "cuda" else torch.float32
pytestmark = pytest.mark.skipif(
    not (CUDA or INTERPRET), reason="CUDA, or a CPU process where this module imports Triton first"
)

HEADS, KV_HEADS, DIM, BLOCK, PAGE, TOP, LAYERS, LAYER = 4, 2, 16, 4, 128, 8, 3, 1
POSITIONS = (2, 13, 31, 300, 511)


def _load():
    """Load qsa_decode.py by path: runs without the engine's native build."""
    path = Path(__file__).resolve().parents[1] / "resin_models_cuda" / "qwen4" / "qsa_decode.py"
    spec = importlib.util.spec_from_file_location("qwen4_qsa_decode_under_test", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _inputs(seed: int):
    g = torch.Generator().manual_seed(seed)
    rows = len(POSITIONS)
    pages = (max(POSITIONS) + 1 + PAGE - 1) // PAGE + 1
    kv = torch.randn(rows * pages * LAYERS + 1, 2, PAGE, KV_HEADS, DIM, generator=g)
    # Layer-0 units of each row's pages, scattered over the arena (the layer adds its index).
    units = (torch.randperm(rows * pages, generator=g) * LAYERS).view(rows, pages)
    selected = torch.full((rows, TOP), 10**9, dtype=torch.long)  # ids past the count are never read
    for row, position in enumerate(POSITIONS):
        complete = (position + 1) // BLOCK
        count = min(complete, TOP)
        selected[row, :count] = torch.randperm(complete, generator=g)[:count]
    query = torch.randn(rows, HEADS, DIM, generator=g) * 2.0
    projected = torch.randn(rows, HEADS, 2 * DIM, generator=g)
    move = dict(device=DEVICE)
    kv = kv.to(dtype=DTYPE, **move)
    gate = projected.to(dtype=DTYPE, **move)[..., DIM:]
    return (
        query.to(dtype=DTYPE, **move),
        gate,
        kv[:, 0],
        kv[:, 1],
        units.to(**move),
        selected.to(**move),
        torch.tensor(POSITIONS, **move),
    )


def reference(query, gate, keys, values, units, selected, positions, scale):
    rows, heads, dim = query.shape
    group = heads // KV_HEADS
    outputs = []
    for row in range(rows):
        complete, tail = divmod(int(positions[row]) + 1, BLOCK)
        count = min(complete, selected.shape[1])
        blocks = [int(b) for b in selected[row, :count]] + ([complete] if tail else [])
        tokens = torch.tensor(
            [b * BLOCK + t for b in blocks for t in range(BLOCK if b != complete else tail)],
            device=query.device,
        )
        unit = units[row, tokens // PAGE] + LAYER
        k = keys[unit, tokens % PAGE].float()
        v = values[unit, tokens % PAGE].float()
        q = query[row].float().view(KV_HEADS, group, dim)
        p = (torch.einsum("hgd,nhd->hgn", q, k) * scale).softmax(-1)
        outputs.append(torch.einsum("hgn,nhd->hgd", p, v).reshape(heads * dim))
    attended = torch.stack(outputs).to(query.dtype)
    return attended * torch.sigmoid(gate.reshape(rows, -1))


def _run(module, args):
    query, gate, keys, values, units, selected, positions = args
    return module.qsa_decode(
        query, gate, keys, values, units, LAYER, selected, positions,
        scale=DIM**-0.5, block=BLOCK, pdl=False,
    )


def test_split_plan_covers_every_entry():
    module = _load()
    for rows in (1, 2, 5, 8, 16, 64):
        for top in (1, 8, 512):
            split_entries, splits = module.split_plan(rows, 2, top)
            assert split_entries % module.ENTRIES == 0
            assert (splits - 1) * split_entries < top + 1 <= splits * split_entries
    # Batch 1 at the model's selection width spreads over the SMs instead of 2 programs.
    assert module.split_plan(1, 2, 512)[1] * 2 >= 128


def test_mode_switch(monkeypatch):
    module = _load()
    monkeypatch.delenv(module.MODE_ENV, raising=False)
    assert module.decode_mode() == "flashinfer"
    monkeypatch.setenv(module.MODE_ENV, "split")
    assert module.decode_mode() == "split"
    monkeypatch.setenv(module.MODE_ENV, "Split")
    with pytest.raises(ValueError, match="RESIN_QWEN4_QSA_DECODE"):
        module.decode_mode()


def _stage(module, args):
    query, gate, keys, values, units, selected, positions = args
    rows, heads, dim = query.shape
    split_entries, splits = module.split_plan(rows, KV_HEADS, TOP)
    part_out = torch.full((rows, heads, splits, dim), 7.0, dtype=torch.float32)
    part_lse = torch.full((rows, heads, splits), 7.0, dtype=torch.float32)
    try:
        module._qsa_split_kernel[(rows, KV_HEADS, splits)](
            query, keys, values, units, units.stride(0), selected, selected.stride(0), positions, part_out, part_lse,
            LAYER, DIM**-0.5, keys.stride(0), keys.stride(1), HEADS=heads, KV_HEADS=KV_HEADS, DIM=dim, BLOCK=BLOCK,
            PAGE=PAGE, TOP=TOP, SPLITS=splits, SPLIT_ENTRIES=split_entries, ENTRIES=module.ENTRIES,
            QUERY_ROWS=module.QUERY_ROWS, USE_PDL=False)
    except Exception as error:  # noqa: BLE001
        pytest.fail(f"{type(error).__name__} {error}"[:200], pytrace=False)
    return part_out, part_lse, splits


def test_a():
    _stage(_load(), _inputs(0))


def test_b():
    _, lse, _ = _stage(_load(), _inputs(0))
    assert not torch.isnan(lse).any()


def test_c():
    _, lse, _ = _stage(_load(), _inputs(0))
    assert torch.isfinite(lse[:, :, 0]).all()


def test_d():
    out, lse, _ = _stage(_load(), _inputs(0))
    assert torch.isfinite(out[:, :, 0]).all()


def _merge(module, args, fill):
    out_parts, lse, splits = _stage(module, args)
    out_parts = torch.where(torch.isfinite(lse)[..., None], out_parts, fill)
    gate = args[1]
    rows = gate.shape[0]
    out = torch.full((rows, HEADS * DIM), 5.0, dtype=torch.float32)
    try:
        module._qsa_merge_kernel[(rows * HEADS,)](
            out_parts, lse, gate, gate.stride(0), gate.stride(1), out, HEADS=HEADS, DIM=DIM, SPLITS=splits,
            SPLITS_POW2=triton_next_pow2(splits), CHUNK=module.MERGE_CHUNK, USE_PDL=False)
    except Exception as error:  # noqa: BLE001
        pytest.fail(f"{type(error).__name__} {error}"[:200], pytrace=False)
    return out


def triton_next_pow2(n):
    return 1 << (n - 1).bit_length()


def test_e():
    _merge(_load(), _inputs(0), 7.0)


def test_f():
    assert torch.isfinite(_merge(_load(), _inputs(0), 7.0)).all()


def test_g():
    assert torch.isfinite(_merge(_load(), _inputs(0), float("nan"))).all()


def test_h():
    module = _load()
    args = _inputs(0)
    try:
        _run(module, args)
    except Exception as error:  # noqa: BLE001
        pytest.fail(f"{type(error).__name__} {error}"[:200], pytrace=False)


def test_i():
    assert _run(_load(), _inputs(0)).shape == (len(POSITIONS), HEADS * DIM)


def test_split_decode_runs_and_is_finite():
    got = _run(_load(), _inputs(0))
    assert got.shape == (len(POSITIONS), HEADS * DIM)
    assert torch.isfinite(got.float()).all()


# One case per row (named by position), so a failure names the row it is in.
@pytest.mark.parametrize("seed", [0, 1])
@pytest.mark.parametrize("row", range(len(POSITIONS)), ids=[f"position{p}" for p in POSITIONS])
def test_split_decode_matches_gathered_attention(row, seed):
    module = _load()
    args = _inputs(seed)
    expected = reference(*args, DIM**-0.5)[row].float()
    got = _run(module, args)[row].float()
    tolerance = 2e-2 if DTYPE == torch.bfloat16 else 1e-4
    error = (got - expected).abs().max().item()
    assert error <= tolerance, f"row at position {POSITIONS[row]}: max error {error}"


@pytest.mark.skipif(DEVICE != "cuda", reason="CUDA graphs")
def test_graph_replay_matches_eager():
    module = _load()
    args = _inputs(3)
    eager = _run(module, args)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        _run(module, args)  # compile outside capture
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = _run(module, args)
    captured.fill_(float("nan"))
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(captured, eager)
