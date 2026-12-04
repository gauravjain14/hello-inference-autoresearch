"""DSpark's confidence head: the reference formula and runner bookkeeping."""

from contextlib import nullcontext
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from resin import BatchPhase, BatchPlan, SamplingParams
from resin.backend.cuda.parallel import TensorParallelContext
from resin.backend.speculative import SpeculativeStats
from resin_models_cuda.deepseek_v41.cuda import DeepSeekV41CudaRunner
from resin_models_cuda.deepseek_v41.model import (
    ConfidenceHead,
    MarkovHead,
    Transformer,
)
from resin_models_cuda.deepseek_v41.speculation import DraftConfidenceStats

VOCAB, RANK, DIM = 16, 4, 6


def _last_stage():
    torch.manual_seed(0)
    args = SimpleNamespace(vocab_size=VOCAB, dspark_markov_rank=RANK)
    markov = MarkovHead(args, TensorParallelContext())
    confidence = ConfidenceHead(DIM + RANK)
    for parameter in (*markov.parameters(), *confidence.parameters()):
        torch.nn.init.normal_(parameter)
    return SimpleNamespace(markov_head=markov, confidence_head=confidence)


def _reference_confidence(last, hidden, anchors, drafts):
    """DeepSeek's DSparkBlock.forward_head loop, then vLLM's sigmoid."""
    output_ids = torch.cat((anchors[:, None], drafts), dim=1)
    embeds = [last.markov_head(output_ids[:, i])[1] for i in range(drafts.shape[1])]
    features = torch.cat((hidden, torch.stack(embeds, dim=1)), dim=-1)
    logits = features.float() @ last.confidence_head.proj.weight.float().T
    return torch.sigmoid(logits.squeeze(-1))


@pytest.mark.parametrize("width", [1, 3, 5])
def test_draft_confidence_matches_the_reference_head(width):
    last = _last_stage()
    hidden = torch.randn(3, width, DIM)
    anchors = torch.tensor([1, 2, 3])
    drafts = torch.randint(0, VOCAB, (3, width))
    model = SimpleNamespace(mtp=[last])

    confidence = Transformer.draft_confidence(model, hidden, anchors, drafts)

    assert confidence.shape == (3, width)
    torch.testing.assert_close(
        confidence, _reference_confidence(last, hidden, anchors, drafts)
    )
    assert ((confidence > 0) & (confidence < 1)).all()


def test_confidence_stats_compare_survival_with_accepted_prefixes():
    stats = DraftConfidenceStats(3, "cpu")
    confidence = torch.tensor([[0.5, 0.5, 0.5], [1.0, 0.25, 1.0]])
    stats.record(confidence, torch.tensor([0, 3]))
    stats.record(torch.tensor([[0.8]]), torch.tensor([1]))  # a narrower step

    snapshot = stats.snapshot()
    assert snapshot["rows"] == [3, 2, 2]
    # survival: row 0 = .5, .25, .125; row 1 = 1, .25, .25; then .8 at position 0
    assert snapshot["predicted_accepted"] == pytest.approx([2.3, 0.5, 0.375])
    assert snapshot["observed_accepted"] == [2, 1, 1]


def test_confidence_stats_reject_rows_that_do_not_match():
    stats = DraftConfidenceStats(2, "cpu")
    with pytest.raises(ValueError, match="same rows"):
        stats.record(torch.ones(2, 3), torch.zeros(2, dtype=torch.long))
    with pytest.raises(ValueError, match="same rows"):
        stats.record(torch.ones(2, 2), torch.zeros(3, dtype=torch.long))


def _graph_runner(*, confidence):
    runner: Any = object.__new__(DeepSeekV41CudaRunner)
    runner.device = torch.device("cpu")
    runner.speculative_draft_tokens = 2
    runner.vocab_size = 10
    runner.parallel_groups = None
    runner.profile_graph_phases = False
    runner._speculation = SpeculativeStats(2)
    runner._graph_device_caches = {}
    runner._graph_inputs = {}
    runner._graph_logits = {}
    runner._graph_confidence = {}
    if confidence:
        runner._confidence_stats = DraftConfidenceStats(2, "cpu")
    runner._cache = SimpleNamespace(
        graph_cache=lambda *_args: object(),
        graph_device_inputs=lambda _cache: {},
    )
    runner._new_phase_timing = lambda *_args: None
    runner._parallel_graph_capacity = lambda *_args, **_kwargs: nullcontext()
    runner._reset_model_state = lambda: None
    runner._broadcast_tokens = lambda value: value
    drafts = torch.tensor([[2, 6], [3, 4]])
    calls = []

    def draft(*_args, confidence=False, **_kwargs):
        calls.append(confidence)
        if confidence:
            # FP32 like the head's own output; the graph step runs under a BF16 default.
            return drafts, torch.tensor([[0.9, 0.5], [0.6, 0.6]], dtype=torch.float32)
        return drafts

    logits = torch.zeros(2, 3, 10)
    runner._model = SimpleNamespace(
        draft=draft,
        forward_verify=lambda *_args, **_kwargs: (logits, object()),
        commit_dspark_main_block=lambda *_args, **_kwargs: None,
    )
    targets = torch.tensor([[2, 4, 7], [3, 4, 5]])
    runner._sampler = SimpleNamespace(
        empty=lambda rows, device: SimpleNamespace(),
        graph_inputs=lambda _sampling: {},
        sample_block=lambda *_args, **_kwargs: targets.clone(),
    )
    return runner, calls


def _launch(runner):
    step = runner._new_dspark_graph_step((2, 128))
    step.inputs["token_ids"].copy_(torch.tensor([[2], [3]]))
    step.inputs["positions"].copy_(torch.tensor([13, 24]))
    step.launch()
    return step.output.clone()


def test_confidence_off_drafts_without_the_head_and_records_nothing():
    runner, calls = _graph_runner(confidence=False)
    _launch(runner)
    assert calls == [False]
    assert runner._graph_confidence == {}
    assert runner.draft_confidence_stats is None


def test_confidence_on_changes_no_graph_output():
    off, _ = _graph_runner(confidence=False)
    on, calls = _graph_runner(confidence=True)
    assert torch.equal(_launch(on), _launch(off))
    assert calls == [True]
    torch.testing.assert_close(
        on._graph_confidence[(2, 128)], torch.tensor([[0.9, 0.5], [0.6, 0.6]])
    )


def test_recorded_confidence_covers_the_plans_rows_not_graph_padding():
    runner, _ = _graph_runner(confidence=True)
    runner._graph_confidence[(4, 128)] = torch.tensor(
        [[0.5, 0.5], [1.0, 1.0], [0.9, 0.9], [0.9, 0.9]]  # rows 2-3 are padding
    )
    plan = BatchPlan(
        sequence_ids=[7, 8],
        context_lengths=[13, 24],
        token_ids=[2, 3],
        token_indptr=[0, 1, 2],
        sampling_params=[SamplingParams()] * 2,
        phase=BatchPhase.DECODE,
    )
    runner._record_confidence((4, 128), plan, torch.tensor([1, 2, 0, 0]))
    runner._record_confidence((4, 128), None, torch.tensor([1, 2, 0, 0]))

    assert runner.draft_confidence_stats == {
        "rows": [2, 2],
        "predicted_accepted": pytest.approx([1.5, 1.25]),
        "observed_accepted": [2, 1],
    }


def test_draft_confidence_is_validated_before_any_device_work():
    with pytest.raises(ValueError, match="draft_confidence must be a boolean"):
        DeepSeekV41CudaRunner("unused", max_seq_len=8, device="cpu", draft_confidence=1)
    with pytest.raises(ValueError, match="requires DSpark speculation"):
        DeepSeekV41CudaRunner(
            "unused", max_seq_len=8, device="cpu", draft_confidence=True
        )
