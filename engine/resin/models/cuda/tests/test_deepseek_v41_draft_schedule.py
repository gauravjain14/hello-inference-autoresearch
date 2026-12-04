"""Load-adaptive DSpark verification: draft widths per decode-graph bucket."""

from contextlib import nullcontext
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch

from resin import BatchPhase, BatchPlan, SamplingParams
from resin.backend.speculative import SpeculativeStats
from resin_models_cuda.deepseek_v41 import cuda as runtime
from resin_models_cuda.deepseek_v41.cuda import DeepSeekV41CudaRunner
from resin_models_cuda.deepseek_v41.speculation import DraftSchedule

VOCAB = 50


def test_schedule_steps_down_with_the_batch_bucket():
    schedule = DraftSchedule.parse(5, [[8, 4], [32, 2], [64, 2]])
    widths = [schedule.for_rows(rows) for rows in (1, 7, 8, 31, 32, 64, 512)]
    assert widths == [5, 5, 4, 4, 2, 2, 2]
    assert schedule.narrowest == 2
    assert DraftSchedule.parse(5, ()).for_rows(512) == 5
    assert DraftSchedule.parse(5, ()).narrowest == 5


@pytest.mark.parametrize(
    "steps, message",
    [
        ([[8, 6]], "never grow"),
        ([[8, 0]], "never grow"),
        ([[8, 2], [16, 3]], "never grow"),
        ([[8, 2], [8, 1]], "increase"),
        ([[0, 2]], "increase"),
        ([[8]], "pairs"),
        ([[8, 2.0]], "pairs"),
    ],
)
def test_schedule_rejects_steps_that_are_not_load_adaptive(steps, message):
    with pytest.raises(ValueError, match=message):
        DraftSchedule.parse(5, steps)


def test_schedule_requires_speculation():
    with pytest.raises(ValueError, match="requires DSpark speculation"):
        DraftSchedule.parse(0, [[8, 2]])


def test_runner_validates_the_schedule_before_any_device_work():
    with pytest.raises(ValueError, match="never grow"):
        DeepSeekV41CudaRunner(
            "unused",
            max_seq_len=8,
            device="cpu",
            speculative_draft_tokens=2,
            draft_tokens_by_batch=[[4, 3]],
        )


def _target_next(token, position):
    """The toy target's greedy next token after ``token`` at ``position``."""
    return (5 * token + 3 * position + 1) % VOCAB


def _greedy(token, position, count):
    tokens = []
    for offset in range(count):
        token = _target_next(token, position + offset)
        tokens.append(token)
    return tokens


class _ToyModel:
    """A target whose greedy continuation is ``_target_next`` and a drafter
    that is right for a varying number of positions, then wrong."""

    def __init__(self):
        self.widths = []
        self.calls = 0

    def draft(self, anchors, positions, *, cache, block_size=None, confidence=False):
        assert not confidence
        self.widths.append(block_size)
        self.calls += 1
        rows = []
        for row, (token, position) in enumerate(
            zip(anchors.flatten().tolist(), positions.tolist())
        ):
            drafts = _greedy(token, position, block_size)
            right = (self.calls + row) % (block_size + 1)
            rows.append(drafts[:right] + [(d + 1) % VOCAB for d in drafts[right:]])
        return torch.tensor(rows)

    def forward_verify(self, verify_ids, positions, graph_seq_len, *, cache):
        rows, width = verify_ids.shape
        logits = torch.zeros(rows, width, VOCAB)
        for row in range(rows):
            for column in range(width):
                token = int(verify_ids[row, column])
                position = int(positions[row]) + column
                logits[row, column, _target_next(token, position)] = 1.0
        return logits, object()

    def commit_dspark_main_block(self, *_args, **_kwargs):
        pass

    def clear_rejected_speculative_state(self, *_args, **_kwargs):
        pass


def _toy_runner(schedule):
    runner: Any = object.__new__(DeepSeekV41CudaRunner)
    runner.device = torch.device("cpu")
    runner.speculative_draft_tokens = 3
    runner.vocab_size = VOCAB
    runner.parallel_groups = None
    runner.profile_graph_phases = False
    runner._speculation = SpeculativeStats(3)
    if schedule:
        runner._draft_schedule = DraftSchedule.parse(3, schedule)
    runner._graph_device_caches = {}
    runner._graph_inputs = {}
    runner._graph_logits = {}
    runner._graph_confidence = {}
    runner._dspark_phase_events = {}
    runner._cache = SimpleNamespace(
        graph_cache=lambda *_args: object(),
        graph_device_inputs=lambda _cache: {},
        graph_plan_inputs=lambda *_args: {},
    )
    runner._new_phase_timing = lambda *_args: None
    runner._parallel_graph_capacity = lambda *_args, **_kwargs: nullcontext()
    runner._reset_model_state = lambda: None
    runner._broadcast_tokens = lambda value: value
    runner._sampler = SimpleNamespace(
        empty=lambda rows, device: SimpleNamespace(),
        graph_inputs=lambda _sampling: {},
        sample_block=lambda logits, _sampling: logits.argmax(-1),
    )
    runner._model = _ToyModel()
    return runner


def _capture(runner, shape):
    """Build the decode graph step at ``shape`` and replay it on each call."""
    step = runner._new_dspark_graph_step(shape)

    def run_cuda_graph(mode, replayed, inputs):
        assert (mode, replayed) == ("decode", shape)
        for name in ("token_ids", "positions"):
            values = torch.as_tensor(np.asarray(inputs[name], dtype=np.int64))
            step.inputs[name].copy_(values.view(step.inputs[name].shape))
        step.launch()
        return step.output

    runner._run_cuda_graph = run_cuda_graph


def _decode(runner, shape, anchors, positions, steps):
    """Speculative greedy decoding through the runner's graph path."""
    _capture(runner, shape)
    emitted = [[] for _ in anchors]
    for _ in range(steps):
        plan = BatchPlan(
            sequence_ids=list(range(len(anchors))),
            context_lengths=positions,
            token_ids=anchors,
            token_indptr=list(range(len(anchors) + 1)),
            sampling_params=[SamplingParams()] * len(anchors),
            phase=BatchPhase.DECODE,
        )
        output = runner._graph_forward(plan, object(), shape=shape)
        rows, offsets = output.token_ids.tolist(), output.token_indptr.tolist()
        for row in range(len(anchors)):
            tokens = rows[offsets[row] : offsets[row + 1]]
            emitted[row] += tokens
            positions[row] += len(tokens)
            anchors[row] = tokens[-1]
    return emitted


@pytest.mark.parametrize("schedule", [(), ((4, 2),), ((2, 1),)])
@pytest.mark.parametrize("shape", [(2, 256), (4, 256)])
def test_scheduled_widths_emit_the_targets_greedy_tokens(monkeypatch, schedule, shape):
    monkeypatch.setattr(runtime, "pad_sampling_inputs", lambda *_args: {})
    runner = _toy_runner(schedule)
    anchors, positions = [7, 11], [20, 33]
    start = list(zip(anchors, positions))

    emitted = _decode(runner, shape, list(anchors), list(positions), steps=6)

    width = DraftSchedule.parse(3, schedule).for_rows(shape[0])
    assert set(runner._model.widths) == {width}
    assert runner._speculation.drafts == 6 * len(anchors) * width
    for row, (token, position) in enumerate(start):
        assert emitted[row] == _greedy(token, position, len(emitted[row]))
        assert len(emitted[row]) >= 6  # at least the bonus token every step


def test_schedule_off_keeps_the_full_width_in_every_bucket(monkeypatch):
    monkeypatch.setattr(runtime, "pad_sampling_inputs", lambda *_args: {})
    runner = _toy_runner(())
    for shape in ((2, 256), (64, 256)):
        assert runner._graph_draft_tokens(shape) == 3
        step = runner._new_dspark_graph_step(shape)
        assert step.output.shape == (shape[0], 2 * 3 + 1)


def test_synthetic_acceptance_must_fit_the_narrowest_scheduled_width():
    runner = _toy_runner(((4, 2),))
    runner._synthetic_level = torch.full((1,), -1.0)
    runner.set_synthetic_acceptance(3.0)
    assert runner._synthetic_level.item() == 2.0
    with pytest.raises(ValueError, match="narrowest scheduled draft width"):
        runner.set_synthetic_acceptance(3.51)
