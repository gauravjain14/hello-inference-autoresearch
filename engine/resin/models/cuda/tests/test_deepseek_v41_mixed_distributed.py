"""Coordinated MIXED steps (DP + EP): capacity demands and rank-invariant FFN calls (CPU)."""

from types import SimpleNamespace

import pytest
import torch

from resin import BatchPhase
from resin.backend.distributed import StepContext
from resin_models_cuda.deepseek_v41.cuda import DeepSeekV41CudaRunner, PreparedMixedStep
from resin_models_cuda.deepseek_v41.experts import MoE
from resin_models_cuda.deepseek_v41.mixed import MixedDemands, MixedRankDemand
from resin_models_cuda.deepseek_v41.model import (
    FfnPath,
    FfnRequest,
    PrefillRow,
    Transformer,
    VerifyRows,
)


def test_a_rank_demand_round_trips_through_one_vote_record():
    demand = MixedRankDemand(True, False, (4, 2048), 160, 2048, 140)
    record = demand.record()
    assert len(record) == 6  # one control-plane record
    assert MixedRankDemand.from_record(record) == demand
    idle = MixedRankDemand(False, True, (0, 0), 0, 0, 0)
    assert MixedRankDemand.from_record(idle.record()) == idle


def test_every_rank_derives_each_exchanges_largest_demand():
    decoding = MixedRankDemand(True, True, (8, 4096), 7 * 4, 0, 0)
    prefilling = MixedRankDemand(True, True, (0, 0), 140, 2048, 1)
    # (decode rows, prefill rows, first prefill tokens) per replica.
    rows = [(7, 0, 0), (0, 3, 2048)]
    demands = MixedDemands.agree([decoding, prefilling], rows, verify_width=4)
    assert demands.ffn_graphs and demands.draft_graph
    assert demands.draft_shape == (8, 4096)
    assert demands.first_tokens == 2048  # max(7 * 4 + 0, 0 * 4 + 2048)
    assert demands.first_consumer_rows == 140
    assert (demands.later_tokens, demands.later_consumer_rows) == (2048, 1)
    # One verify-heavy replica sets round 0's tokens.
    demands = MixedDemands.agree([decoding, decoding], [(7, 0, 0), (2, 0, 0)], 4)
    assert demands.first_tokens == 28
    # A rank without graphs (or without a fitting draft graph) makes every rank eager.
    eager = MixedRankDemand(False, False, (0, 0), 0, 0, 0)
    demands = MixedDemands.agree([decoding, eager], rows, 4)
    assert not demands.ffn_graphs and not demands.draft_graph
    with pytest.raises(ValueError):
        MixedDemands.agree([], rows, 4)


class _Gate:
    topk = 2
    weight = torch.zeros(1)

    def __call__(self, hidden, ids):
        # Decode rows (no ids) route to experts 0/1, prompt rows to 2/3.
        base = 0 if ids is None else 2
        rows = hidden.shape[0]
        indices = torch.tensor([base, base + 1], dtype=torch.int32).repeat(rows, 1)
        return torch.full((rows, 2), 0.5), indices


def _moe():
    moe = MoE.__new__(MoE)
    torch.nn.Module.__init__(moe)
    moe.dim = 4
    moe.gate = _Gate()
    moe.routed = lambda x, indices, weights: x.float() * 2
    moe.shared_experts = lambda x: x.float() + 1
    return moe


def test_merged_ffn_makes_one_expert_call_even_without_rows():
    moe, calls = _moe(), []

    def experts(hidden, indices, weights):
        calls.append(
            (tuple(hidden.shape), indices.tolist(), indices.dtype, weights.dtype)
        )
        return hidden * 10

    decode = torch.ones(2, 4, dtype=torch.bfloat16)
    prompt = torch.full((1, 3, 4), 2.0, dtype=torch.bfloat16)
    out = moe.forward_mixed([(decode, None), (prompt, torch.ones(1, 3))], experts)
    assert [tuple(part.shape) for part in out] == [(2, 4), (1, 3, 4)]
    assert torch.equal(out[0], decode * 10) and torch.equal(out[1], prompt * 10)
    # One call over all rows, each group routed by its own router.
    assert calls == [((5, 4), [[0, 1]] * 2 + [[2, 3]] * 3, torch.int32, torch.float32)]
    calls.clear()
    assert moe.forward_mixed([], experts) == []
    assert calls == [((0, 4), [], torch.int32, torch.float32)]
    # Without a region, the routed and shared experts run directly.
    (direct,) = moe.forward_mixed([(decode, None)])
    assert torch.equal(direct, (decode.float() * 2 + decode.float() + 1).bfloat16())


class _Layer:
    def __init__(self, name):
        self.name, self.calls = name, []

    def forward_ffn_merged(self, requests):
        self.calls.append(len(requests))
        return [request.value + 1 for request in requests]


def _fake_transformer(layers):
    def run_layers(ids, positions, capacity, cache, cp=None, *, lockstep, **kwargs):
        assert lockstep
        value = int(ids.sum())
        for layer in layers:
            value = yield layer, FfnRequest(value, None, FfnPath.EXPAND, None)
        return torch.tensor([value]), None

    def prefill_run_args(ids, start, cache, **kwargs):
        return (ids, None, start + ids.shape[1], cache, None), {"prefill": True}

    return SimpleNamespace(
        layers=layers,
        _run_layers=run_layers,
        _prefill_run_args=prefill_run_args,
        _verify_positions=lambda ids, position: position,
        head=lambda hidden, full_logits=False: hidden,
    )


@pytest.mark.parametrize("parts", ["both", "verify", "prefill", "none"])
def test_a_mixed_round_makes_one_ffn_call_per_layer_whatever_rows_a_rank_holds(parts):
    layers = [_Layer(name) for name in "abc"]
    model = _fake_transformer(layers)
    verify = VerifyRows(torch.tensor([[1, 2]]), torch.tensor([5]), 8, None)
    prefill = PrefillRow(torch.tensor([[3, 4, 5]]), 0, None)
    verify_result, prefill_result = Transformer.forward_verify_and_prefill(
        model,
        verify if parts in ("both", "verify") else None,
        prefill if parts in ("both", "prefill") else None,
    )
    present = {"both": 2, "verify": 1, "prefill": 1, "none": 0}[parts]
    assert [layer.calls for layer in layers] == [[present]] * 3
    assert (verify_result is None) == (parts in ("prefill", "none"))
    assert (prefill_result is None) == (parts in ("verify", "none"))
    if verify_result is not None:
        assert int(verify_result[0]) == 3 + 3  # ids sum, +1 per layer
    if prefill_result is not None:
        assert int(prefill_result[0]) == 12 + 3


_CATALOGS = {
    "draft": [(1, 4096), (2, 4096), (4, 4096), (8, 4096), (8, 65536)],
    "prefill": [
        (n, 1) for n in (1, 2, 4, 8, 16, 32, 64, 128, 160, 256, 512, 1024, 2048)
    ],
    "prefill_mixed": [
        (n, 1) for n in (1, 2, 4, 8, 16, 32, 64, 128, 160, 256, 512, 1024, 2048, 2080)
    ],
}


def _schedule(demands, mixed_rows, consumers=None, error=None):
    """Every rank's MixedSchedule for one vote whose records are ``demands``."""
    schedules = []
    for demand in demands:
        runner = object.__new__(DeepSeekV41CudaRunner)
        runner.speculative_draft_tokens = 3
        runner._replay_consumer_layers = lambda: consumers

        def select(mode, *, match, fallback="shape"):
            return next((shape for shape in _CATALOGS[mode] if match(shape)), None)

        def vote(operation, record, *, validation_error=None):
            assert record == demand.record()
            assert operation.endswith(
                repr(None if consumers is None else (consumers.start, consumers.stop))
            )
            if validation_error or error:
                raise ValueError(validation_error or error)
            return [item.record() for item in demands]

        runner._select_cuda_graph = select
        runner._distributed_graph_vote = vote
        context = StepContext(
            None, 1, BatchPhase.MIXED, (), 0, 0, tuple(map(tuple, mixed_rows))
        )
        prepared = PreparedMixedStep(None, None, None, (), None, demand)
        schedules.append(runner._agree_mixed_schedule(context, prepared))
    assert all(schedule == schedules[0] for schedule in schedules)  # rank-invariant
    return schedules[0]


def test_the_capacity_vote_covers_every_ranks_rows_in_every_exchange():
    # Skewed step under compact replay: rank 0 decodes 7 rows; rank 1 prefills a
    # 2,048-token chunk that compacts to 140 consumer rows, then a placeholder chunk.
    decoding = MixedRankDemand(True, True, (8, 4096), 7 * 4, 0, 0)
    prefilling = MixedRankDemand(True, True, (0, 0), 140, 2048, 1)
    consumers = range(2, 9)
    schedule = _schedule([decoding, prefilling], [(7, 0, 0), (0, 2, 2048)], consumers)
    assert schedule.drafts and schedule.draft_shape == (8, 4096)
    assert schedule.first_round == (2048, dict.fromkeys(consumers, 160))
    assert schedule.later_rounds == (2048, dict.fromkeys(consumers, 1))
    assert schedule.rounds == 2
    # Verify rows beside a full chunk need a mixed bucket past the chunk size.
    both = MixedRankDemand(True, True, (8, 4096), 8 * 4 + 2048, 0, 0)
    schedule = _schedule([both, prefilling], [(8, 1, 2048), (0, 2, 2048)])
    assert schedule.first_round == (2080, {})
    assert schedule.later_rounds[0] == 2048
    # One rank without graphs (or without a fitting draft graph): eager everywhere.
    eager = MixedRankDemand(False, False, (0, 0), 0, 0, 0)
    schedule = _schedule([decoding, eager], [(7, 0, 0), (0, 0, 0)])
    assert schedule.drafts and schedule.draft_shape is None
    assert schedule.first_round == schedule.later_rounds == (None, {})
    assert schedule.rounds == 1
    # No decode rows anywhere: no draft stage on any rank.
    schedule = _schedule([prefilling, prefilling], [(0, 2, 2048), (0, 1, 64)])
    assert not schedule.drafts and schedule.draft_shape is None
    # A rank's validation error fails every rank in the vote, before any exchange.
    with pytest.raises(ValueError, match="rows do not match"):
        _schedule(
            [decoding, prefilling],
            [(7, 0, 0), (0, 2, 2048)],
            error="ValueError: rows do not match",
        )


def test_empty_expert_joins_use_the_routed_rows_layout():
    """An eager expert exchange sizes receive buffers by the local dtypes, so a
    rank without rows must send what routed rows carry (FP32 weights, int32 ids)."""
    moe, calls = _moe(), []
    moe.gate.weight = torch.zeros(1, dtype=torch.bfloat16)
    moe.routed = lambda x, indices, weights: calls.append(
        (x.dtype, indices.dtype, weights.dtype)
    ) or torch.zeros(x.shape, dtype=torch.float32)
    moe.shared_experts = lambda x: pytest.fail("no shared expert without rows")
    moe.forward_empty()
    moe.forward_mixed([])
    assert calls == [(torch.bfloat16, torch.int32, torch.float32)] * 2


def test_an_empty_join_sends_what_an_active_ranks_exchange_carries():
    """MoE.forward_empty (a rank without rows joining an eager expert exchange) must send the same per-row layout as
    an active rank, whose routing comes from the real Gate: an eager exchange sizes its receive buffers by the local
    dtypes and widths. Batch 4 (ed68aa9) sent BF16 weights here while active ranks send FP32; lane M's e2ed8fd fixed
    it and reached the LC through lane-m-c16 (d4078bb)."""
    from resin_models_cuda.deepseek_v41.model import Gate, ModelArgs

    args = ModelArgs(dim=16, n_routed_experts=8, n_activated_experts=2, score_func="sqrtsoftplus")
    gate = Gate(args)
    with torch.no_grad():
        gate.weight.copy_(torch.randn(8, 16).to(gate.weight.dtype))
        gate.bias.zero_()
    gate.weight.data = gate.weight.data.to(torch.bfloat16)  # checkpoint dtype
    calls = []
    moe = MoE.__new__(MoE)
    torch.nn.Module.__init__(moe)
    moe.dim, moe.gate, moe.decode_overlap_stream = 16, gate, None
    moe.routed = lambda x, indices, weights: calls.append(
        (x.dtype, x.shape[1:], indices.dtype, indices.shape[1:], weights.dtype, weights.shape[1:])
    ) or torch.zeros(x.shape, dtype=torch.float32)
    moe.shared_experts = lambda x: torch.zeros(x.shape, dtype=torch.float32)
    moe.forward(torch.randn(3, 16, dtype=torch.bfloat16), None)  # an active rank's decode rows
    moe.forward(torch.randn(1, 5, 16, dtype=torch.bfloat16), torch.arange(5)[None])  # and prompt rows
    moe.forward_empty()
    active, prompt, empty = calls
    assert active == prompt == empty, (active, empty)
    assert empty[4] == torch.float32 and empty[2] == torch.int32 and empty[5] == (2,)
