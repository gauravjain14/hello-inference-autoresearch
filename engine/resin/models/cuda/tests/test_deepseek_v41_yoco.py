"""Consumer compaction preserves full compressed history and bounded SWA writes."""

from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch
from test_deepseek_v41_batch import cache_and_positions, physical

from resin_models_cuda.deepseek_v41.yoco import compact_metadata, compact_runtime


def test_compact_metadata_preserves_page_ownership_masks_and_placeholder_history():
    cache, positions = cache_and_positions()
    original = cache.prepare_metadata(positions)
    original._selected[(1, 2)] = (torch.empty(0), torch.empty(0))
    original_stores = original.slot_mapping_store_swa.clone()
    chosen = torch.tensor([2, 3, 4, -1])
    compact = compact_metadata(original, chosen, swa_start=128)
    assert compact.positions.tolist() == [
        row[[2, 3, 4, 0]].tolist() for row in positions
    ]
    assert compact.valid_token_mask.reshape(3, 4).tolist() == [[True] * 3 + [False]] * 3
    assert compact._selected == {}
    assert original._selected
    assert torch.equal(original.slot_mapping_store_swa, original_stores)
    for row in range(3):
        for query, source in enumerate((2, 3, 4, 0)):
            torch.testing.assert_close(
                compact.block_tables[row * 4 + query],
                original.block_tables[row * 5 + source],
            )
            pos = int(positions[row, source])
            valid = query != 3
            writable = valid and pos >= 128
            assert compact.slot_mapping_store_swa[row, query] == (
                physical(cache, 0, row, pos) if writable else -1
            )
            assert compact.state_block_idx[row, query] == (
                original.state_block_idx[row, source] if writable else -1
            )
            for ratio in (1, 2):
                assert compact.klen[ratio][row, query] == (
                    (pos + 1) // ratio if valid else 0
                )
                assert compact.slot_mapping_store_ca[ratio][row, query] == (
                    original.slot_mapping_store_ca[ratio][row, source]
                    if writable
                    else -1
                )
            start = max(0, pos + 1 - 128)
            expected = [
                physical(cache, 0, row, key) if valid and key >= 128 else -1
                for key in range(start, pos + 1)
            ]
            expected += [-1] * (128 - len(expected))
            assert compact.kv_swa_index[row, query].tolist() == expected
    # The early real placeholders retain causal compressed reads despite having
    # no consumer SWA rectangle yet. Only CP padding gets zero compressed length.
    assert compact.klen[1][0].tolist() == [3, 4, 5, 0]
    assert (compact.slot_mapping_store_swa[0] == -1).all()
    selected = torch.zeros(3, 4, 2, dtype=torch.int32)
    selected[..., 1] = compact.klen[2] - 1
    mapped = compact.compressed_indices(20, 2, selected)
    for row in range(3):
        for query in range(4):
            for slot in range(2):
                logical = int(selected[row, query, slot])
                assert mapped[row, query, slot] == (
                    physical(cache, 1, row, logical * 2, 2)
                    if 0 <= logical < compact.klen[2][row, query]
                    else -1
                )


def test_runtime_compaction_rebuilds_query_caches_and_slices_candidate_rows():
    cache, positions = cache_and_positions()
    frame = cache.prepare_metadata(positions)
    indices = torch.arange(3 * 5 * 2).reshape(3, 5, 2).int()
    candidates = indices.flatten(0, 1) + 100
    runtime = dict(
        metadata=frame,
        indices=indices,
        candidate_blocks=candidates,
        index_metadata=object(),
        prefill_layout=object(),
        prefill_compressed=object(),
        full_index_kv_stored={20},
    )
    chosen = torch.tensor([3, 4, -1])
    result = compact_runtime(runtime, chosen, swa_start=128)
    assert result["full_index_kv_stored"] == {20}
    assert result["swa_start"] == 128
    assert result["metadata"] is not frame
    assert torch.equal(result["indices"][:, :2], indices[:, 3:])
    assert (result["indices"][:, 2] == -1).all()
    candidate_rows = result["candidate_blocks"].reshape(3, 3, 2)
    assert torch.equal(candidate_rows[:, :2], candidates.reshape(3, 5, 2)[:, 3:])
    assert (candidate_rows[:, 2] == -1).all()
    for name in ("index_metadata", "prefill_layout", "prefill_compressed"):
        assert name not in result and name in runtime


@pytest.mark.parametrize("lower", [128, 140])
def test_prefill_gather_clamps_consumer_swa_but_keeps_complete_c1(monkeypatch, lower):
    from resin_models_cuda.deepseek_v41 import attention

    cache, positions = cache_and_positions()
    frame = cache.row(1).prepare_metadata(positions[1:2])
    runtime = compact_runtime(
        dict(metadata=frame, indices=torch.zeros(1, 5, 2, dtype=torch.int32)),
        torch.tensor([2, 3, 4, -1]),
        swa_start=lower,
    )
    reads = []

    def gather(_cache, indices):
        reads.append(indices.clone())
        return indices.flatten().float()[:, None].expand(-1, 512)

    monkeypatch.setattr(attention, "gather_kv", gather)
    fake_cache = SimpleNamespace(
        window_rows=lambda history: history + 1000,
        window_cache=lambda _layer: None,
        compressed_rows=lambda _layer, _ratio, history: history + 2000,
        compressed_cache=lambda _layer: None,
        geometry=SimpleNamespace(compressed_offsets={20: 0}),
    )
    values, indices = attention.prefill_inputs(
        SimpleNamespace(layer_id=20, window_size=128, ratio=1),
        fake_cache,
        runtime["metadata"],
        131,
        runtime,
    )
    start = min(lower, 131)
    assert reads[0].tolist() == [list(range(1000 + start, 1131))]
    assert reads[1].tolist() == [list(range(2000, 2131))]
    assert values.shape[0] == 131 + max(0, 131 - lower)
    assert values[max(0, 131 - lower), 0] == 2000  # Oldest C1 key is retained.
    assert (indices[0, -1, :128] == -1).all()  # CP pad has no SWA reads.
    for row, pos in enumerate(runtime["metadata"].positions[0, :3].tolist()):
        actual = indices[0, row, :128]
        actual = actual[actual >= 0].tolist()
        assert actual == [
            key - lower for key in range(max(lower, pos + 1 - 128), pos + 1)
        ]
    # Full-row masking and actual compaction expose identical keys to retained
    # queries, including the complete compressed history in either path.
    full = compact_runtime(
        dict(metadata=frame, indices=torch.zeros(1, 5, 2, dtype=torch.int32)),
        torch.arange(5),
        swa_start=lower,
    )
    full_values, full_indices = attention.prefill_inputs(
        SimpleNamespace(layer_id=20, window_size=128, ratio=1),
        fake_cache,
        full["metadata"],
        131,
        full,
    )
    assert torch.equal(full_values, values)
    assert torch.equal(full_indices[:, 2:5], indices[:, :3])


def _row_id_cache():
    """A cache whose window and compressed rows are their positions + 1000 and + 2000."""
    return SimpleNamespace(
        window_rows=lambda history: history + 1000,
        window_cache=lambda _layer: None,
        compressed_rows=lambda _layer, _ratio, history: history + 2000,
        compressed_cache=lambda _layer: None,
        geometry=SimpleNamespace(compressed_offsets={20: 0}),
    )


def _native_rows_inputs(positions, *, swa_start, capacity, selected):
    metadata = SimpleNamespace(
        positions=positions,
        valid_token_mask=torch.ones(positions.numel(), dtype=torch.bool),
    )
    runtime = {"indices": selected}
    if swa_start is not None:
        runtime["swa_start"] = swa_start
    return _row_id_cache(), metadata, capacity, runtime


def _k1_layer(layer_id=20, ratio=1):
    """An attention layer for prefill_native_rows, with its [window, compressed] row-overflow flags."""
    return SimpleNamespace(
        layer_id=layer_id,
        window_size=128,
        ratio=ratio,
        native_row_overflow=torch.zeros(2, dtype=torch.bool),
    )


def test_native_prefill_rows_before_the_replay_suffix_have_no_window_history():
    """K1 prefill on Hopper: a compacted chunk ending before swa_start keeps one placeholder query and has no SWA
    history rows at all. Its window must be all -1 (it raised IndexError on the prefilling rank alone, after the
    producer layers' expert exchanges, leaving its EP peers in the boundary layer's dispatch)."""
    from resin_models_cuda.deepseek_v41 import attention

    layer = _k1_layer()
    # 7,286-token prompt, swa_start = 7,286 - 140; the first 2,048-token chunk keeps only its last row.
    inputs = _native_rows_inputs(
        torch.tensor([[2047]]),
        swa_start=7146,
        capacity=2048,
        selected=torch.tensor([[[0, 5, -1]]], dtype=torch.int32),
    )
    window, extra = attention.prefill_native_rows(layer, *inputs)
    assert window.dtype == torch.int32 and window.shape == (1, 1, 128)
    assert (window == -1).all()
    assert extra.dtype == torch.int32 and extra.tolist() == [[[2000, 2005, -1]]]
    # The window table is shared by every consumer layer of the forward.
    again, _ = attention.prefill_native_rows(layer, *inputs)
    assert again is window
    assert not layer.native_row_overflow.any()


@pytest.mark.parametrize("swa_start", [0, 128, 130])
def test_native_prefill_rows_match_prefill_inputs(monkeypatch, swa_start):
    """With nonempty histories, K1's window and compressed rows are the cache rows of exactly the keys that the
    BF16 path (prefill_inputs) gathers and indexes. swa_start 0 keeps every row and metadata unchanged (replay
    off); 128 and 130 are compact replay chunks keeping the rows from swa_start on."""
    from resin_models_cuda.deepseek_v41 import attention

    cache, positions = cache_and_positions()
    frame = cache.row(1).prepare_metadata(positions[1:2])  # positions 126..130
    capacity = 131
    generator = torch.Generator().manual_seed(0)
    selected = torch.randint(
        -1, capacity, (1, 5, 8), generator=generator, dtype=torch.int32
    )
    # The retained rows of a compact replay chunk, as forward_prefill builds them.
    kept = torch.arange(min(max(swa_start - 126, 0), 4), 5)
    runtime = compact_runtime(
        dict(metadata=frame, indices=selected), kept, swa_start=swa_start
    )
    # Every gathered key is its cache row id, so the BF16 indices name rows directly.
    monkeypatch.setattr(
        attention, "gather_kv", lambda _cache, rows: rows.reshape(-1, 1).float()
    )
    layer = _k1_layer()
    keys, indices = attention.prefill_inputs(
        layer, _row_id_cache(), runtime["metadata"], capacity, dict(runtime)
    )
    window, extra = attention.prefill_native_rows(
        layer, _row_id_cache(), runtime["metadata"], capacity, dict(runtime)
    )
    expected = torch.where(indices >= 0, keys[indices.clamp_min(0), 0].int(), -1)
    assert torch.equal(torch.cat((window, extra), -1), expected)
    assert (window >= 0).any() and (extra >= 0).any()
    assert not layer.native_row_overflow.any()


def test_native_prefill_rows_clamp_and_flag_an_index_past_the_table():
    """An index past its table is a bug, but on the GPU gathering with it is an asynchronous device-side assert. It
    is clamped to the last row and flags the layer's table, for the runner to raise at its host sync."""
    from resin_models_cuda.deepseek_v41 import attention

    layer = _k1_layer()
    inputs = _native_rows_inputs(
        torch.tensor([[2047]]),
        swa_start=None,
        capacity=2048,
        selected=torch.tensor([[[2047, 2048, -1]]], dtype=torch.int32),
    )
    window, extra = attention.prefill_native_rows(layer, *inputs)
    assert (window >= 0).all()
    assert extra.tolist() == [[[4047, 4047, -1]]]  # 2048 is clamped to the last row.
    assert layer.native_row_overflow.tolist() == [False, True]


@pytest.mark.parametrize(
    "size,indices,rows,flagged",
    [
        (4, [-1, 0, 3], [-1, 1000, 1003], False),  # -1 is the "no row" sentinel.
        (4, [-2, 0, 3], [-1, 1000, 1003], True),  # Below -1: no row.
        (4, [-1, 0, 4], [-1, 1000, 1003], True),  # Past the end: the last row.
        # In an empty table, every index but -1 is out of range.
        (0, [-1, -1], [-1, -1], False),
        (0, [-1, 0], [-1, -1], True),
    ],
)
def test_native_rows_clamp_and_flag_an_index_outside_the_table(
    size, indices, rows, flagged
):
    """Any index outside the table other than -1 is clamped and sets the flag, which later in-range calls keep."""
    from resin_models_cuda.deepseek_v41 import attention

    table = torch.arange(1000, 1000 + size)[None]
    overflow = torch.zeros((), dtype=torch.bool)
    translated = attention._native_rows(table, torch.tensor([indices]), overflow)
    assert translated.dtype == torch.int32 and translated.tolist() == [rows]
    assert bool(overflow) == flagged
    attention._native_rows(table, torch.tensor([[-1]]), overflow)
    assert bool(overflow) == flagged


def test_native_rows_without_triton_run_the_torch_path(monkeypatch):
    """hopper.native_rows, _native_rows' GPU path, runs the torch path when Triton is unavailable (its kernel failed
    to import) instead of launching the missing kernel."""
    from resin_models_cuda.deepseek_v41 import attention, hopper

    calls = []
    torch_path = attention._native_rows_torch
    monkeypatch.setattr(hopper, "_native_rows_kernel", None)
    monkeypatch.setattr(
        attention,
        "_native_rows_torch",
        lambda *args: calls.append(args) or torch_path(*args),
    )
    table = torch.arange(1000, 1004)[None]
    overflow = torch.zeros((), dtype=torch.bool)
    rows = hopper.native_rows(table, torch.tensor([[-2, -1, 0, 3, 4]]), overflow)
    assert len(calls) == 1
    assert rows.dtype == torch.int32 and rows.tolist() == [[-1, -1, 1000, 1003, 1003]]
    assert bool(overflow)


def test_native_prefill_rows_without_compressed_history():
    """A one-token C2 prefill has no compressed position yet (capacity // ratio == 0)."""
    from resin_models_cuda.deepseek_v41 import attention

    layer = _k1_layer(layer_id=3, ratio=2)
    inputs = _native_rows_inputs(
        torch.tensor([[0]]),
        swa_start=None,
        capacity=1,
        selected=torch.full((1, 1, 4), -1, dtype=torch.int32),
    )
    window, extra = attention.prefill_native_rows(layer, *inputs)
    assert window[0, 0, 0] == 1000 and (window[0, 0, 1:] == -1).all()
    assert (extra == -1).all() and extra.shape == (1, 1, 4)
    assert not layer.native_row_overflow.any()


class _HostStager:
    """TensorStager without pinned buffers, for runner steps on a CPU-only host."""

    def __init__(self, _device):
        pass

    def device(self, _name, values, dtype):
        return torch.as_tensor(values, dtype=dtype)


def _k1_runner(monkeypatch, overflow):
    """A DeepSeekV41CudaRunner for the runner side of NativeRowOverflow, with one prefill entry's scaffolding on the
    CPU. Its rows, sampler and format_output are stubs: each prefill row does what its plan names, "ok", "flag" (set
    layer 2's compressed flag, as _native_rows does for a clamped index) or "raise". format_output records the rows
    of every plan it formats."""
    from resin.backend.cuda import runner as base
    from resin.backend.cuda.failures import CudaFailureGuard
    from resin_models_cuda.deepseek_v41 import cuda

    runner = object.__new__(cuda.DeepSeekV41CudaRunner)
    runner._model = SimpleNamespace(native_row_overflow=overflow, prefill_boundary=None)
    runner.device = torch.device("cpu")
    runner._cuda_failure = CudaFailureGuard(lambda: None, label="test step")
    runner._continuation = SimpleNamespace(drain=lambda: None)
    runner._cache = SimpleNamespace(
        tensorize=lambda plan, staging: SimpleNamespace(row=lambda slot: None)
    )
    runner._prefill_graphs = runner._prefill_compute_context = nullcontext
    runner._distributed_prefill_graphs = lambda context, **kwargs: nullcontext()
    runner._swa_replay_tokens = 0
    runner._sample_target = lambda logits, plan, step: logits.argmax(-1)
    formatted = []

    def prefill_row(plan, slot, input_ids, positions, cache):
        if plan.rows[slot] == "flag":
            overflow.flags[2, 1] = True
        elif plan.rows[slot] == "raise":
            raise ValueError("prefill row failed")
        return torch.zeros(1, 1, 8)

    def format_output(logits, output, plan, *, prompt_logprobs):
        formatted.append(plan.rows)
        return "output"

    runner._prefill_row = prefill_row
    monkeypatch.setattr(cuda, "format_output", format_output)
    monkeypatch.setattr(cuda, "TensorStager", _HostStager)
    monkeypatch.setattr(base, "TensorStager", _HostStager)
    return runner, formatted


def _k1_prefill(runner, entry, *rows):
    """One prefill step of three-token rows through forward_paged (one replica) or forward_distributed."""
    from resin import BatchPhase
    from resin_models_cuda.deepseek_v41 import cuda

    spans = tuple((3 * slot, 3 * slot + 3) for slot in range(len(rows)))
    plan = SimpleNamespace(
        phase=BatchPhase.PREFILL,
        needs_prompt_logprobs=False,
        rows=rows,
        token_ids=[0] * 3 * len(rows),
        positions=[0, 1, 2] * len(rows),
    )
    if entry == "forward_paged":
        return cuda.forward_paged(runner, plan, spans, None)
    return runner.forward_distributed(
        plan,
        SimpleNamespace(phase=BatchPhase.PREFILL, max_num_sequences=len(rows)),
        prepared=cuda.PreparedBatch(spans, None),
    )


@pytest.mark.parametrize("entry", ["forward_paged", "forward_distributed"])
def test_prefill_raises_a_flagged_native_row_index_after_its_output_sync(
    monkeypatch, entry
):
    """The runner side of NativeRowOverflow, through both step entries: _prefill stages the flags behind its rows'
    attention, and the step checks them after format_output's copy to the host (its existing sync). A set flag fails
    the step inside its CudaFailureGuard, as PostAcceptCudaError naming the layer and table. The next prefill clears
    the flags before its rows and passes."""
    from resin.backend.cuda.failures import PostAcceptCudaError
    from resin_models_cuda.deepseek_v41.attention import NativeRowOverflow

    overflow = NativeRowOverflow(4)
    runner, formatted = _k1_runner(monkeypatch, overflow)
    with pytest.raises(
        PostAcceptCudaError,
        match=r"clamped an out-of-range sparse attention index .*\(layer 2 compressed\)",
    ):
        _k1_prefill(runner, entry, "ok", "flag")
    assert formatted == [("ok", "flag")]
    assert _k1_prefill(runner, entry, "ok") == "output"
    assert not overflow.flags.any()


@pytest.mark.parametrize("entry", ["forward_paged", "forward_distributed"])
def test_a_prefill_that_raises_before_staging_its_flags_does_not_fail_the_next(
    monkeypatch, entry
):
    """A prefill whose second row raises after its first row set a flag never stages or checks the flags. The next
    prefill clears them before its first row, so it neither fails nor takes the blame for the earlier step."""
    from resin.backend.cuda.failures import PostAcceptCudaError
    from resin_models_cuda.deepseek_v41.attention import NativeRowOverflow

    overflow = NativeRowOverflow(4)
    runner, formatted = _k1_runner(monkeypatch, overflow)
    with pytest.raises(PostAcceptCudaError, match="prefill row failed"):
        _k1_prefill(runner, entry, "flag", "raise")
    assert overflow.flags.any() and not formatted
    assert _k1_prefill(runner, entry, "ok") == "output"
    assert not overflow.flags.any()


def test_full_index_source_store_uses_full_metadata_before_query_compaction(
    monkeypatch,
):
    import sys

    from resin_models_cuda.deepseek_v41.indexer import store_index_kv

    cache, positions = cache_and_positions()
    frame = cache.prepare_metadata(positions)
    observed = []
    monkeypatch.setitem(
        sys.modules,
        "resin_models_cuda.deepseek_v41.upstream.fused_transform",
        SimpleNamespace(
            CastArgs=lambda *args, **kwargs: (args, kwargs),
            NormArgs=lambda *args: args,
            RopeArgs=lambda *args, **kwargs: (args, kwargs),
            KVCacheOutArgs=lambda *args: args,
            fused_norm_rope_hadamard_cast_store_kvcache=lambda *args, **kwargs: (
                observed.append((args, kwargs))
            ),
        ),
    )
    indexer = SimpleNamespace(
        owns_k=True,
        layer=20,
        ratio=1,
        head_dim=4,
        rope_dim=2,
        wk=lambda value: value + 2,
        k_norm=SimpleNamespace(weight=torch.ones(4), eps=1e-6),
    )
    target = object()
    latent = torch.arange(60).reshape(3, 5, 4).float()
    store_index_kv(
        indexer,
        latent,
        SimpleNamespace(index_cache=lambda _: target),
        torch.ones(512, 1, dtype=torch.complex64),
        frame,
    )
    args, kwargs = observed[0]
    assert torch.equal(args[0], (latent + 2).flatten(0, 1))
    assert kwargs["out_args"][0] is target
    assert torch.equal(kwargs["out_args"][1], frame.slot_mapping_store_ca[1].flatten())


@pytest.mark.parametrize("prefill", [False, True])
def test_compact_index_query_does_not_overwrite_pre_stored_full_source(
    monkeypatch, prefill
):
    import sys

    from resin_models_cuda.deepseek_v41 import indexer as operations

    cache, _ = cache_and_positions()
    positions = torch.tensor([[0, 1]])
    metadata = cache.row(0).prepare_metadata(positions)
    writes = []
    monkeypatch.setattr(
        operations,
        "store_index_kv",
        lambda *args, prefill: writes.append((args, prefill)),
    )
    monkeypatch.setitem(
        sys.modules,
        "deep_gemm",
        SimpleNamespace(
            get_num_sms=lambda: 148,
            get_paged_mqa_logits_metadata=lambda *args, **kwargs: None,
            fp8_fp4_paged_mqa_logits=lambda q, kv, weights, lengths, table, schedule, width, **kwargs: (
                torch.ones(len(lengths), width)
            ),
        ),
    )
    selection = SimpleNamespace(
        topk=lambda scores, count, **kwargs: (
            None,
            torch.zeros(len(scores), count, dtype=torch.int32),
        )
    )
    monkeypatch.setitem(
        sys.modules, "deep_select", SimpleNamespace(interface=selection)
    )
    monkeypatch.setitem(sys.modules, "deep_select.interface", selection)
    monkeypatch.setitem(
        sys.modules,
        "resin_models_cuda.deepseek_v41.upstream.candidate_blocks",
        SimpleNamespace(
            candidate_block_max=None,
            get_candidate_compact_lens=None,
            restore_candidate_indices_inplace=None,
        ),
    )
    monkeypatch.setitem(
        sys.modules,
        "resin_models_cuda.deepseek_v41.upstream.fused_transform",
        SimpleNamespace(
            CastArgs=lambda *args, **kwargs: None,
            RopeArgs=lambda *args, **kwargs: None,
            fused_norm_rope_hadamard_cast_store_kvcache=lambda value, **kwargs: (
                value,
                torch.ones(len(value), 1),
            ),
        ),
    )
    indexer = SimpleNamespace(
        owns_k=True,
        layer=20,
        ratio=1,
        head_dim=4,
        local_heads=1,
        n_heads=1,
        rope_dim=2,
        topk=1,
        max_kv_len=8,
        candidate_source=-1,
        weights_proj=lambda hidden: torch.ones(*hidden.shape[:2], 1),
    )
    fake_cache = SimpleNamespace(index_cache=lambda _: torch.zeros(1, 128, 1, 68))
    hidden, query = torch.zeros(1, 2, 1), torch.zeros(1, 2, 1, 4)
    freqs = torch.ones(8, 1, dtype=torch.complex64)
    for stored in (False, True):
        runtime = dict(metadata=metadata)
        if stored:
            runtime["full_index_kv_stored"] = {20}
        output = operations.paged_index(
            indexer,
            hidden,
            query,
            None,
            positions,
            2,
            fake_cache,
            freqs,
            runtime,
            prefill=prefill,
        )
        assert output.shape == (1, 2, 1)
    assert len(writes) == 1
    assert writes[0][1] == prefill
