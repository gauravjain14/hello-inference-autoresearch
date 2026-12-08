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

HEADS, KV_HEADS, DIM, BLOCK, PAGE, TOP, LAYERS, LAYER = 4, 2, 64, 4, 128, 8, 3, 1  # DIM: two merge slices
POSITIONS = (2, 13, 31, 127, 300, 511)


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


def reference(query, gate, keys, values, units, selected, positions, scale, *, shift: int = 0):
    rows, heads, dim = query.shape
    group = heads // KV_HEADS
    outputs = []
    for row in range(rows):
        complete, tail = divmod(int(positions[row]) + 1, BLOCK)
        count = min(complete, selected.shape[1])
        blocks = [int(b) for b in selected[row, :count]] + ([complete] if tail else [])
        tokens = torch.tensor(
            [b * BLOCK + t + shift for b in blocks for t in range(BLOCK if b != complete else tail)],
            device=query.device,
        )
        unit_row = 0 if units.shape[0] == 1 else row
        unit = units[unit_row, tokens // PAGE] + LAYER
        k = keys[unit, tokens % PAGE].float()
        v = values[unit, tokens % PAGE].float()
        q = query[row].float().view(KV_HEADS, group, dim)
        p = (torch.einsum("hgd,nhd->hgn", q, k) * scale).softmax(-1)
        outputs.append(torch.einsum("hgn,nhd->hgd", p, v).reshape(heads * dim))
    attended = torch.stack(outputs).to(query.dtype)
    return attended * torch.sigmoid(gate.reshape(rows, -1))


def _run(module, args, *, shift: int = 0):
    query, gate, keys, values, units, selected, positions = args
    return module.qsa_decode(
        query, gate, keys, values, units, LAYER, selected, positions,
        scale=DIM**-0.5, block=BLOCK, pdl=False, shift=shift,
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
    monkeypatch.delenv(module.MAX_ROWS_ENV, raising=False)
    assert module.split_max_rows() is None
    monkeypatch.setenv(module.MAX_ROWS_ENV, "4")
    assert module.split_max_rows() == 4
    for bad in ("0", "-1", "four", ""):
        monkeypatch.setenv(module.MAX_ROWS_ENV, bad)
        with pytest.raises(ValueError, match="RESIN_QWEN4_QSA_SPLIT_MAX_ROWS"):
            module.split_max_rows()


def test_split_decode_runs_and_is_finite():
    got = _run(_load(), _inputs(0))
    assert got.shape == (len(POSITIONS), HEADS * DIM)
    assert torch.isfinite(got.float()).all()


# One case per row (named by position), so a failure names the row it is in.
@pytest.mark.parametrize("shift", [0, 1])
@pytest.mark.parametrize("seed", [0, 1])
@pytest.mark.parametrize("row", range(len(POSITIONS)), ids=[f"position{p}" for p in POSITIONS])
def test_split_decode_matches_gathered_attention(row, seed, shift):
    module = _load()
    args = _inputs(seed)
    expected = reference(*args, DIM**-0.5, shift=shift)[row].float()
    got = _run(module, args, shift=shift)[row].float()
    tolerance = 2e-2 if DTYPE == torch.bfloat16 else 1e-4
    error = (got - expected).abs().max().item()
    assert error <= tolerance, f"row at position {POSITIONS[row]} (shift={shift}): max error {error}"


def test_split_decode_broadcasts_single_unit_row_with_shift():
    """Prompt sparse queries (N queries sharing one cache row's units [1, pages]) with shift=1."""
    module = _load()
    query, gate, keys, values, units, selected, positions = _inputs(2)
    shared_units = units[:1].contiguous()
    args = (query, gate, keys, values, shared_units, selected, positions)
    expected = reference(*args, DIM**-0.5, shift=1).float()
    got = _run(module, args, shift=1).float()
    tolerance = 2e-2 if DTYPE == torch.bfloat16 else 1e-4
    error = (got - expected).abs().max().item()
    assert error <= tolerance, f"shared-units shift=1 max error {error}"
    got_forced = module.qsa_decode(
        query, gate, keys, values, shared_units, LAYER, selected, positions,
        scale=DIM**-0.5, block=BLOCK, pdl=False, shift=1, force_splits=1,
    ).float()
    error_forced = (got_forced - expected).abs().max().item()
    assert error_forced <= tolerance, f"force_splits=1 shared-units shift=1 max error {error_forced}"


def test_split_decode_packed_mtp_stride_with_shift():
    """Packed MTP blocks (1 KV unit + trailing index keys per block, non-power-of-two stride)."""
    module = _load()
    query, gate, keys, values, units, selected, positions = _inputs(4)
    # Build packed storage: [blocks, 2 * PAGE * KV_HEADS * DIM + PAGE * 32] matching 288 KiB layout.
    blocks = keys.shape[0]
    page_elems = PAGE * KV_HEADS * DIM
    index_elems = PAGE * 32
    block_elems = 2 * page_elems + index_elems
    packed = torch.zeros(blocks * block_elems, dtype=keys.dtype, device=keys.device)
    stride = (block_elems, KV_HEADS * DIM, DIM, 1)
    p_keys = torch.as_strided(packed, keys.shape, stride, storage_offset=0)
    p_values = torch.as_strided(packed, values.shape, stride, storage_offset=page_elems)
    p_keys.copy_(keys)
    p_values.copy_(values)
    # Layer 0 (MTP_GROUP has only layer 0)
    layer0_units = (units + LAYER).contiguous()
    got = module.qsa_decode(
        query, gate, p_keys, p_values, layer0_units, 0, selected, positions,
        scale=DIM**-0.5, block=BLOCK, pdl=False, shift=1, force_splits=1,
    ).float()
    expected = reference(query, gate, keys, values, units, selected, positions, DIM**-0.5, shift=1).float()
    tolerance = 2e-2 if DTYPE == torch.bfloat16 else 1e-4
    error = (got - expected).abs().max().item()
    assert error <= tolerance, f"packed MTP stride shift=1 max error {error}"


@pytest.mark.skipif(DEVICE != "cuda", reason="CUDA graphs")
@pytest.mark.parametrize("shift", [0, 1])
def test_graph_replay_matches_eager(shift):
    module = _load()
    args = _inputs(3)
    eager = _run(module, args, shift=shift)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        _run(module, args, shift=shift)  # compile outside capture
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = _run(module, args, shift=shift)
    captured.fill_(float("nan"))
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(captured, eager)
