"""Mixed steps: MIXED-plan helpers, local rows, the lockstep layer driver and the runner's mixed step (CPU)."""

from contextlib import contextmanager
from types import SimpleNamespace

import numpy as np
import pytest

from resin import BatchPhase, BatchPlan, CacheGroupPlan, ForwardOutput, SamplingParams
from resin.backend.distributed import StepContext
from resin_models_cuda.deepseek_v41.cuda import DeepSeekV41CudaRunner
from resin_models_cuda.deepseek_v41.mixed import (
    LocalRows,
    PrefillSegment,
    concat_outputs,
    local_parts,
    select_rows,
    split_mixed_plan,
)
from resin_models_cuda.deepseek_v41.model import (
    FfnPath,
    FfnRequest,
    drive_layers_together,
)

BLOCK = 16
PACKING = 4  # blocks per slab: rows share slabs, so most slot numbers are nonzero
DECODE, PREFILL = BatchPhase.DECODE, BatchPhase.PREFILL
CONTEXTS = [40, 17, 0, 30]
LENGTHS = [1, 1, 5, 3]  # token_indptr [0, 1, 2, 7, 10]
TOKENS = list(range(100, 100 + sum(LENGTHS)))


def _group(index, first_block):
    """One history group: each row owns consecutive blocks covering context + tokens,
    PACKING blocks per slab (block b is slot b % PACKING of slab 1 + b // PACKING)."""
    indptr, slabs, slots, starts = [0], [], [], []
    append_slabs, append_slots, append_offsets = [], [], []
    block = first_block
    for context, tokens in zip(CONTEXTS, LENGTHS, strict=True):
        count = -(-(context + tokens) // BLOCK)
        row = list(range(block, block + count))
        block += count
        slabs += [1 + b // PACKING for b in row]
        slots += [b % PACKING for b in row]
        starts.append(0)
        indptr.append(len(slabs))
        for position in range(context, context + tokens):
            b = row[position // BLOCK]
            append_slabs.append(1 + b // PACKING)
            append_slots.append(b % PACKING)
            append_offsets.append(position % BLOCK)
    return CacheGroupPlan(
        group_index=index,
        blocks_per_slab=PACKING,
        block_indptr=indptr,
        block_slab_ids=slabs,
        block_slotnums=slots,
        block_table_start_indices=starts,
        append_slab_ids=append_slabs,
        append_slotnums=append_slots,
        append_block_offsets=append_offsets,
    )


def _mixed_plan():
    # Row 2 scores predecessors 2..5 (its next prompt tokens), row 3 predecessor 7.
    return BatchPlan(
        sequence_ids=[11, 12, 13, 14],
        context_lengths=CONTEXTS,
        token_ids=TOKENS,
        token_indptr=[0, 1, 2, 7, 10],
        phase=BatchPhase.MIXED,
        row_phases=[DECODE, DECODE, PREFILL, PREFILL],
        cache_groups=[_group(0, 1), _group(1, 50)],
        sampling_params=[SamplingParams(temperature=0.25 * (i + 1)) for i in range(4)],
        prompt_score_indices=[2, 3, 4, 5, 7],
        prompt_score_token_ids=[103, 104, 105, 106, 108],
        prompt_score_indptr=[0, 0, 0, 4, 5],
        prompt_score_top_counts=[1, 1, 1, 1, 2],
        prompt_target_indptr=[0, 1, 1, 2, 2, 3],
        prompt_target_token_ids=[7, 9, 11],
    )


def test_split_mixed_plan_keeps_each_rows_tokens_leases_and_scores():
    plan = _mixed_plan()
    decode, prefill = split_mixed_plan(plan)
    assert decode.phase == DECODE and prefill.phase == PREFILL
    assert decode.sequence_ids.tolist() == [11, 12]
    assert decode.token_ids.tolist() == TOKENS[:2]
    assert decode.token_indptr.tolist() == [0, 1, 2]
    assert decode.context_lengths.tolist() == [40, 17]
    assert decode.positions.tolist() == plan.positions[:2].tolist()
    assert not decode.needs_prompt_logprobs
    assert [p.temperature for p in decode.sampling_params] == [0.25, 0.5]
    assert prefill.token_ids.tolist() == TOKENS[2:]
    assert prefill.token_indptr.tolist() == [0, 5, 8]
    assert prefill.positions.tolist() == plan.positions[2:].tolist()
    assert [p.seed for p in prefill.sampling_params] == [
        p.seed for p in plan.sampling_params[2:]
    ]
    assert prefill.prompt_score_indices.tolist() == [0, 1, 2, 3, 5]
    assert prefill.prompt_score_indptr.tolist() == [0, 4, 5]
    assert prefill.prompt_score_token_ids.tolist() == [103, 104, 105, 106, 108]
    assert prefill.prompt_score_top_counts.tolist() == [1, 1, 1, 1, 2]
    assert prefill.prompt_target_indptr.tolist() == [0, 1, 1, 2, 2, 3]
    assert prefill.prompt_target_token_ids.tolist() == [7, 9, 11]
    for source in plan.cache_groups:
        # The fixture places rows' blocks and tokens at nonzero slots, so a
        # dropped or misaligned slot column cannot pass as zeros.
        assert np.count_nonzero(source.block_slotnums) > len(source.block_slotnums) // 2
        assert np.count_nonzero(source.append_slotnums) > 0
    for whole, part, rows, tokens in (
        (plan, decode, [0, 1], slice(0, 2)),
        (plan, prefill, [2, 3], slice(2, 10)),
    ):
        for source, group in zip(whole.cache_groups, part.cache_groups, strict=True):
            assert group.blocks_per_slab == PACKING
            for column in ("block_slab_ids", "block_slotnums"):
                blocks = np.concatenate(
                    [
                        getattr(source, column)[
                            source.block_indptr[r] : source.block_indptr[r + 1]
                        ]
                        for r in rows
                    ]
                )
                assert getattr(group, column).tolist() == blocks.tolist(), column
            assert group.block_table_start_indices.tolist() == [
                source.block_table_start_indices[r] for r in rows
            ]
            for column in (
                "append_slab_ids",
                "append_slotnums",
                "append_block_offsets",
            ):
                assert (
                    getattr(group, column).tolist()
                    == getattr(source, column)[tokens].tolist()
                ), column


def test_select_rows_builds_a_smaller_mixed_plan_and_remaps_score_indices():
    plan = _mixed_plan()
    part = select_rows(plan, [1, 3], BatchPhase.MIXED, [DECODE, PREFILL])
    assert part.num_decode_rows == 1
    assert part.token_ids.tolist() == [TOKENS[1], *TOKENS[7:10]]
    for source, group in zip(plan.cache_groups, part.cache_groups, strict=True):
        assert group.append_slotnums.tolist() == [
            *source.append_slotnums[1:2].tolist(),
            *source.append_slotnums[7:10].tolist(),
        ]
    assert part.token_indptr.tolist() == [0, 1, 4]
    assert part.prompt_score_indices.tolist() == [1]
    assert part.prompt_score_indptr.tolist() == [0, 0, 1]
    assert part.prompt_target_indptr.tolist() == [0, 1]
    assert part.prompt_target_token_ids.tolist() == [11]
    with pytest.raises(ValueError):
        select_rows(plan, [1, 3], BatchPhase.MIXED)


_PLAN_COLUMNS = (
    "sequence_ids",
    "context_lengths",
    "token_ids",
    "token_indptr",
    "positions",
    "prefill_lengths",
    "sampling_mask",
    "prompt_score_indices",
    "prompt_score_indptr",
    "prompt_score_token_ids",
    "prompt_target_indptr",
    "prompt_target_token_ids",
)
_GROUP_COLUMNS = (
    "block_indptr",
    "block_slab_ids",
    "block_slotnums",
    "block_table_start_indices",
    "append_slab_ids",
    "append_slotnums",
    "append_block_offsets",
)


def _assert_same_plan(actual, expected):
    assert actual.phase == expected.phase
    for name in _PLAN_COLUMNS:
        assert getattr(actual, name).tolist() == getattr(expected, name).tolist(), name
    for got, want in zip(actual.cache_groups, expected.cache_groups, strict=True):
        for name in _GROUP_COLUMNS:
            assert getattr(got, name).tolist() == getattr(want, name).tolist(), name
    assert [p.temperature for p in actual.sampling_params] == [
        p.temperature for p in expected.sampling_params
    ]


def test_whole_local_rows_run_every_row_as_split_mixed_plan_splits_it():
    plan = _mixed_plan()
    local = LocalRows.whole(plan)
    assert local == LocalRows(
        (0, 1), (PrefillSegment(2, 0, 5), PrefillSegment(3, 0, 3))
    )
    for part, expected in zip(
        local_parts(plan, local), split_mixed_plan(plan), strict=True
    ):
        _assert_same_plan(part, expected)
    # A pure plan's whole part is the plan itself (what the runner ran before).
    for pure in split_mixed_plan(plan):
        decode, prefill = local_parts(pure, LocalRows.whole(pure))
        assert (decode if pure.phase == DECODE else prefill) is pure
        assert (prefill if pure.phase == DECODE else decode) is None


def test_local_rows_may_hold_any_whole_rows_of_the_plan():
    plan = _mixed_plan()
    decode, prefill = local_parts(plan, LocalRows((1,), (PrefillSegment(3, 0, 3),)))
    _assert_same_plan(decode, select_rows(plan, [1], DECODE))
    _assert_same_plan(prefill, select_rows(plan, [3], PREFILL))
    assert local_parts(plan, LocalRows((0, 1), ()))[1] is None
    assert local_parts(plan, LocalRows((), (PrefillSegment(2, 0, 5),)))[0] is None


@pytest.mark.parametrize(
    "local",
    [
        LocalRows((2,), ()),  # a prefill row is not a decode row
        LocalRows((0, 4), ()),
        LocalRows((-1, 0), ()),
        LocalRows((), (PrefillSegment(1, 0, 1),)),  # a decode row is not a prefill row
        LocalRows((), (PrefillSegment(4, 0, 1),)),
        LocalRows((), (PrefillSegment(2, 0, 6),)),  # row 2 schedules 5 tokens
    ],
)
def test_local_rows_outside_the_plan_are_rejected(local):
    with pytest.raises(ValueError):
        local_parts(_mixed_plan(), local)


def test_local_rows_reject_overlapping_or_unordered_rows_and_bad_segments():
    with pytest.raises(ValueError, match="overlap"):
        LocalRows((), (PrefillSegment(2, 0, 3), PrefillSegment(2, 2, 5)))
    with pytest.raises(ValueError, match="row order"):
        LocalRows((), (PrefillSegment(3, 0, 3), PrefillSegment(2, 0, 5)))
    with pytest.raises(ValueError, match="row order"):
        LocalRows((), (PrefillSegment(3, 0, 0), PrefillSegment(2, 0, 5)))
    with pytest.raises(ValueError, match="distinct"):
        LocalRows((0, 0), ())
    with pytest.raises(ValueError, match="increasing"):
        LocalRows((1, 0), ())
    for start, stop in ((4, 3), (1, 0), (-1, 2), (-1, -1)):  # start > stop, or negative
        with pytest.raises(ValueError, match="start <= stop"):
            PrefillSegment(2, start, stop)
    # Adjacent segments of one row do not overlap.
    LocalRows((), (PrefillSegment(2, 0, 3), PrefillSegment(2, 3, 5)))


def test_an_empty_segment_joins_a_row_without_tokens():
    plan = _mixed_plan()
    for start in (0, 3, 5):  # row 2 schedules 5 tokens
        join = PrefillSegment(2, start, start)
        assert join.empty
        # It holds no tokens, so it overlaps nothing and fits the plan.
        LocalRows((), (PrefillSegment(2, 0, 5), join)).check(plan)
        LocalRows((), (join, PrefillSegment(2, 0, 5))).check(plan)
    with pytest.raises(ValueError, match="ends past"):
        LocalRows((), (PrefillSegment(2, 6, 6),)).check(plan)
    # Context parallelism over two ranks: rank 0 runs row 2 and joins row 3,
    # rank 1 joins row 2 and runs row 3. Both fit the plan; together the
    # non-empty segments cover each row once.
    ranks = [
        LocalRows((0,), (PrefillSegment(2, 0, 5), PrefillSegment(3, 0, 0))),
        LocalRows((1,), (PrefillSegment(2, 5, 5), PrefillSegment(3, 0, 3))),
    ]
    for local in ranks:
        local.check(plan)
        # The default (attention-DP) path runs whole rows only: an empty
        # segment fails, like a partial one, before any exchange.
        with pytest.raises(NotImplementedError, match="empty .join-only. segment"):
            local_parts(plan, local)
    # Whole rows never produce an empty segment.
    assert not any(segment.empty for segment in LocalRows.whole(plan).prefill)


@pytest.mark.parametrize(
    "segments",
    [
        (PrefillSegment(2, 0, 3), PrefillSegment(2, 3, 5), PrefillSegment(3, 0, 3)),
        (PrefillSegment(2, 0, 5), PrefillSegment(3, 1, 3)),
        (PrefillSegment(2, 0, 5), PrefillSegment(3, 0, 0)),
    ],
)
def test_part_of_a_prefill_chunk_or_an_empty_segment_is_not_implemented(segments):
    with pytest.raises(NotImplementedError, match="context-parallel KV gathers"):
        local_parts(_mixed_plan(), LocalRows((0, 1), segments))


def _bare_runner(**attributes):
    runner = object.__new__(DeepSeekV41CudaRunner)
    for name, value in attributes.items():
        setattr(runner, name, value)
    return runner


def test_the_runner_runs_its_local_rows_and_checks_them_before_the_step():
    plan = _mixed_plan()
    assert _bare_runner().local_rows(plan) == LocalRows.whole(plan)
    # A provider that keeps decode row 1 only: the step runs that row alone.
    ran = []

    def forward(part):
        ran.append(part)
        return ForwardOutput(token_ids=_u32([7]), token_indptr=_u32([0, 1]))

    runner = _bare_runner(
        parallel_groups=None,
        _continuation=SimpleNamespace(drain=lambda: None),
        _mixed_forward="fused",
        speculative_draft_tokens=3,
        local_rows=lambda plan: LocalRows((1,), ()),
        forward=forward,
    )
    assert runner._forward_mixed(plan).token_ids.tolist() == [7]
    assert len(ran) == 1
    _assert_same_plan(ran[0], select_rows(plan, [1], DECODE))
    # A coordinated step checks its local rows in validation, before the
    # readiness vote and any expert exchange.
    context = StepContext(
        None, 1, BatchPhase.MIXED, (), plan.num_sequences, plan.num_tokens
    )
    for segment in (PrefillSegment(2, 0, 2), PrefillSegment(2, 0, 0)):
        runner = _bare_runner(
            _mixed_steps=True,
            local_rows=lambda plan, segment=segment: LocalRows((0, 1), (segment,)),
        )
        with pytest.raises(NotImplementedError):
            runner._validate_mixed_distributed(plan, context)


def _u32(values):
    return np.asarray(values, dtype=np.uint32)


def _f32(values):
    return np.asarray(values, dtype=np.float32)


def test_concat_outputs_merges_rows_scores_and_prompt_columns():
    decode = ForwardOutput(
        token_ids=_u32([5, 6, 7]),
        token_indptr=_u32([0, 2, 3]),
        logprobs=_f32([-0.1, -0.2, -0.3]),
        top_indptr=_u32([0, 2, 4, 6]),
        top_token_ids=_u32([5, 1, 6, 1, 7, 1]),
        top_logprobs=_f32([-0.1, -3, -0.2, -3, -0.3, -3]),
    )
    prefill = ForwardOutput(
        token_ids=_u32([8, 9]),
        token_indptr=_u32([0, 1, 2]),
        logprobs=_f32([-0.4]),
        logprob_indptr=_u32([0, 1, 1]),
        prompt_logprobs=_f32([-1, -2, -3, -4, -5]),
        prompt_logprob_indptr=_u32([0, 4, 5]),
    )
    merged = concat_outputs([decode, prefill], [2, 2])
    assert merged.token_ids.tolist() == [5, 6, 7, 8, 9]
    assert merged.token_indptr.tolist() == [0, 2, 3, 4, 5]
    assert merged.logprobs.tolist() == pytest.approx([-0.1, -0.2, -0.3, -0.4])
    assert merged.logprob_indptr.tolist() == [0, 2, 3, 4, 4]
    assert merged.top_indptr.tolist() == [0, 2, 4, 6, 6]
    assert merged.top_token_ids.tolist() == [5, 1, 6, 1, 7, 1]
    assert merged.prompt_logprobs.tolist() == [-1, -2, -3, -4, -5]
    assert merged.prompt_logprob_indptr.tolist() == [0, 0, 0, 4, 5]
    tokens_only = concat_outputs(
        [ForwardOutput(token_ids=_u32([1]), token_indptr=_u32([0, 1])), prefill], [1, 2]
    )
    assert tokens_only.logprob_indptr.tolist() == [0, 0, 1, 1]
    assert tokens_only.prompt_logprob_indptr.tolist() == [0, 0, 4, 5]


def _forward(value, layers=("a", "b", "c")):
    """A stand-in for ``_run_layers(..., lockstep=True)``: one FFN request per layer."""
    for layer in layers:
        value = yield layer, FfnRequest(value, None, FfnPath.FUSED_DECODE, None)
    return value


def test_lockstep_driver_answers_each_layer_once_for_every_forward():
    calls = []

    def ffn(layer, requests):
        calls.append((layer, [request.value for request in requests]))
        return [request.value * 2 + 1 for request in requests]

    assert drive_layers_together((_forward(1), _forward(10)), ffn) == [15, 87]
    assert calls == [("a", [1, 10]), ("b", [3, 21]), ("c", [7, 43])]
    with pytest.raises(RuntimeError):
        drive_layers_together((_forward(1), _forward(1, ("a", "x", "c"))), ffn)
    with pytest.raises(RuntimeError):
        drive_layers_together((_forward(1), _forward(1, ("a", "b"))), ffn)


def test_lockstep_driver_resumes_each_forward_inside_its_own_scope():
    from contextlib import contextmanager, nullcontext

    active, log = [], []

    @contextmanager
    def prefill_scope():
        active.append("prefill")
        try:
            yield
        finally:
            active.pop()

    def forward(value, name):
        for layer in ("a", "b"):
            log.append((name, layer, tuple(active)))
            value = yield layer, FfnRequest(value, None, FfnPath.EXPAND, None)
        log.append((name, "end", tuple(active)))
        return value

    def ffn(layer, requests):
        assert not active  # the shared FFN answer runs outside both scopes
        return [request.value + 1 for request in requests]

    results = drive_layers_together(
        (forward(0, "verify"), forward(10, "prefill")),
        ffn,
        (nullcontext, prefill_scope),
    )
    assert results == [2, 12]
    assert {entry for entry in log if entry[0] == "verify"} == {
        ("verify", "a", ()),
        ("verify", "b", ()),
        ("verify", "end", ()),
    }
    assert {entry for entry in log if entry[0] == "prefill"} == {
        ("prefill", "a", ("prefill",)),
        ("prefill", "b", ("prefill",)),
        ("prefill", "end", ("prefill",)),
    }
    with pytest.raises(ValueError):
        drive_layers_together((forward(0, "verify"),), ffn, (nullcontext, nullcontext))


class _MixedStepRunner:
    """The collaborators of ``DeepSeekV41CudaRunner._mixed_step`` on one rank (no ``schedule``), recording their calls
    and the prefill graph scope each ran in. ``bucket`` set: the draft graph replayed at that batch bucket (padding
    rows drafted as 9)."""

    K = 2

    def __init__(self, bucket=None, capacity=64):
        import torch

        from resin_models_cuda.deepseek_v41.cuda import DeepSeekV41CudaRunner

        self.calls, self.scope = [], []
        self.graph_cache, self.decode_cache = object(), object()
        runner = object.__new__(DeepSeekV41CudaRunner)
        runner.speculative_draft_tokens = self.K
        test = self

        def mixed_drafts(plan, cache_plan, cache, anchors, positions):
            rows = plan.num_sequences
            drafts = torch.arange(1, rows * self.K + 1).view(rows, self.K) + 1000
            if bucket is None:
                return drafts, None, None
            pad = torch.full((bucket - rows, self.K), 9, dtype=drafts.dtype)
            return torch.cat((drafts, pad)), (bucket, capacity), test.graph_cache

        @contextmanager
        def prefill_graphs():
            test.scope.append("prefill")
            try:
                yield
            finally:
                test.scope.pop()

        def record(name, value=None):
            def call(*args, **kwargs):
                test.calls.append((name, bool(test.scope), args, kwargs))
                return value(*args, **kwargs) if callable(value) else value

            return call

        def verify_and_prefill(verify, first, **kwargs):
            rows = verify.ids.shape[0]
            logits = torch.arange(rows, dtype=torch.float32)[:, None, None].expand(rows, self.K + 1, 4)
            return (logits, torch.zeros(rows, self.K + 1, 2)), ("row_logits", "main")

        runner._mixed_drafts = mixed_drafts
        runner._prefill_graphs = prefill_graphs
        runner._prefill_row_inputs = lambda plan, row, input_ids: {"replay_start": None}
        runner._model = SimpleNamespace(
            forward_verify_and_prefill=record("verify", verify_and_prefill),
            commit_dspark_main_block=record("decode_commit"),
        )
        runner._commit_prefill_dspark = record("prefill_commit")
        runner._prefill = record("prefill_rows", ("prefill_logits", None))
        runner._finish_speculative = record("finish", "decode_output")
        runner._sample_target = lambda logits, plan, row: "sampled"
        self.runner = runner

    def step(self, monkeypatch):
        import torch

        from resin_models_cuda.deepseek_v41 import cuda

        monkeypatch.setattr(cuda, "format_output", lambda logits, sampled, plan, **kwargs: "prefill_output")
        self.positions = torch.tensor([40, 17, 5])
        decode = SimpleNamespace(
            plan=SimpleNamespace(num_sequences=3, positions=np.asarray([40, 17, 5])), cache=self.decode_cache,
            token_ids=torch.tensor([7, 8, 6]), positions=self.positions)
        prefill = SimpleNamespace(
            plan=SimpleNamespace(context_lengths=np.asarray([30])),
            cache=SimpleNamespace(row=lambda index: ("prefill_row_cache", index)),
            token_ids=torch.arange(100, 104), positions=torch.arange(30, 34))
        prepared = SimpleNamespace(prefill_rows=[(0, 4)], decode_cache_plan="decode_cache_plan")
        return self.runner._mixed_step(decode, prefill, prepared, merge_ffn=True, schedule=None)

    def call(self, name):
        found = [entry for entry in self.calls if entry[0] == name]
        assert len(found) == 1, name
        return found[0]


def test_mixed_step_verifies_at_the_decode_bucket_and_samples_the_plan_rows(monkeypatch):
    import torch

    stub = _MixedStepRunner(bucket=4)
    assert stub.step(monkeypatch) == ["decode_output", "prefill_output"]
    _, in_scope, (verify, first), kwargs = stub.call("verify")
    verify_ids, positions, capacity = verify.ids, verify.position, verify.graph_seq_len
    # The plan's three rows, then the bucket's padding row as the decode graph runs it: token 0, position 1.
    assert verify_ids.tolist() == [[7, 1001, 1002], [8, 1003, 1004], [6, 1005, 1006], [0, 9, 9]]
    assert positions.tolist() == [40, 17, 5, 1] and capacity == 64
    assert verify.cache is stub.graph_cache and kwargs["merge_ffn"] is True
    assert first.ids.tolist() == [[100, 101, 102, 103]] and first.start_position == 30
    assert kwargs["prefill_scope"] == stub.runner._prefill_graphs and not in_scope
    # The DSpark commit covers the padding row too (graph scratch), outside the prefill scope.
    _, in_scope, (hidden, commit_positions), kwargs = stub.call("decode_commit")
    assert hidden.shape[0] == 4 and commit_positions.tolist() == [40, 17, 5, 1]
    assert kwargs["cache"] is stub.graph_cache and not in_scope
    # Sampling and acceptance see only the plan's rows, with the plan's own cache and positions.
    _, in_scope, args, _ = stub.call("finish")
    plan, cache, positions, drafts, logits, timing = args
    assert cache is stub.decode_cache and positions is stub.positions and not in_scope
    assert drafts.tolist() == [[1001, 1002], [1003, 1004], [1005, 1006]]
    assert logits.shape[0] == 3 and torch.equal(logits[:, 0, 0], torch.tensor([0.0, 1.0, 2.0]))
    # The prefill row's DSpark commit and the remaining prefill rows run inside the prefill graph scope.
    assert stub.call("prefill_commit")[1] and stub.call("prefill_rows")[1]
    order = [entry[0] for entry in stub.calls]
    assert order == ["verify", "prefill_commit", "prefill_rows", "decode_commit", "finish"]


def test_mixed_step_without_a_draft_graph_verifies_the_plan_rows_unpadded(monkeypatch):
    stub = _MixedStepRunner(bucket=None)
    stub.step(monkeypatch)
    _, _, (verify, _first), _ = stub.call("verify")
    verify_ids, positions, capacity = verify.ids, verify.position, verify.graph_seq_len
    assert verify_ids.shape == (3, 3) and positions is stub.positions
    assert capacity == 40 + _MixedStepRunner.K + 1  # the eager decode step's capacity
    assert verify.cache is stub.decode_cache
    _, _, (hidden, commit_positions), kwargs = stub.call("decode_commit")
    assert hidden.shape[0] == 3 and commit_positions is stub.positions and kwargs["cache"] is stub.decode_cache
