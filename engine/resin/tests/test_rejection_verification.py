"""Rejection-sampling verification (resin.backend.cuda.verification): the tokens it emits are distributed as the
target's, at several temperatures, whatever the drafter; it keeps drafts at the rate sum min(p, q); greedy and filtered
rows decide exactly as exact match does."""

from __future__ import annotations

import pytest
import torch

from resin.backend.cuda import verification
from resin.backend.cuda.completion import DeviceAcceptance

V, G = 6, 2


def _logits(seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    target = torch.randn(G + 1, V, generator=g) * 1.5
    draft = target[:G] + torch.randn(G, V, generator=g) * 1.2  # a drafter close to the target, not equal
    return target, draft


def _block(rows: int, temperature: float, seed: int, rejection: bool = True):
    """`rows` verify blocks with the same per-position distributions (independent of the prefix, which the rule does not
    need): drafts drawn from q, the target's own samples drawn from p, independent uniforms."""
    target, draft = _logits(seed)
    g = torch.Generator().manual_seed(seed + 1)
    p = torch.softmax(target / temperature, -1)
    q = torch.softmax(draft / temperature, -1)
    drafts = torch.stack([torch.multinomial(q[j], rows, replacement=True, generator=g) for j in range(G)], 1)
    targets = torch.stack([torch.multinomial(p[j], rows, replacement=True, generator=g) for j in range(G + 1)], 1)
    accepted, bonus = verification.decide(
        drafts, draft.expand(rows, G, V), targets, target.expand(rows, G + 1, V),
        torch.full((rows,), temperature), torch.full((rows,), rejection),
        torch.rand(rows, G, generator=g, dtype=torch.float64), torch.rand(rows, G, generator=g, dtype=torch.float64))
    columns = torch.arange(G + 1)[None, :]
    candidate = torch.cat((drafts, targets[:, -1:]), 1)
    tokens = torch.where(columns < accepted[:, None], candidate, bonus[:, None])
    return tokens, accepted, p, q


def _close(sample: torch.Tensor, p: torch.Tensor) -> None:
    """The empirical distribution of `sample` is `p` within 5 standard errors per token."""
    n = len(sample)
    freq = torch.bincount(sample, minlength=V).double() / n
    se = (p.double() * (1 - p.double()) / n).sqrt().clamp_min(1e-4)
    assert ((freq - p.double()).abs() <= 5 * se).all(), (freq, p)


@pytest.mark.parametrize("temperature", [0.5, 1.0, 1.5])
def test_emitted_tokens_are_distributed_as_the_target(temperature):
    tokens, accepted, p, _ = _block(200_000, temperature, seed=3)
    _close(tokens[:, 0], p[0])  # the first token is always emitted
    _close(tokens[accepted >= 1, 1], p[1])  # the second, whenever the first draft was kept


@pytest.mark.parametrize("temperature", [0.5, 1.0, 1.5])
def test_drafts_are_kept_at_the_rate_sum_min_p_q(temperature):
    _, accepted, p, q = _block(200_000, temperature, seed=5)
    rate = (accepted >= 1).double().mean().item()
    assert rate == pytest.approx(torch.minimum(p[0], q[0]).sum().item(), abs=0.005)


def test_exact_match_rows_decide_as_before():
    tokens, accepted, _, _ = _block(5_000, 1.0, seed=7, rejection=False)
    target, draft = _logits(7)
    g = torch.Generator().manual_seed(8)
    p = torch.softmax(target, -1)
    q = torch.softmax(draft, -1)
    drafts = torch.stack([torch.multinomial(q[j], 5_000, replacement=True, generator=g) for j in range(G)], 1)
    targets = torch.stack([torch.multinomial(p[j], 5_000, replacement=True, generator=g) for j in range(G + 1)], 1)
    accepted, bonus = verification.decide(
        drafts, draft.expand(5_000, G, V), targets, target.expand(5_000, G + 1, V), torch.ones(5_000),
        torch.zeros(5_000, dtype=torch.bool), torch.rand(5_000, G, dtype=torch.float64),
        torch.rand(5_000, G, dtype=torch.float64))
    before = DeviceAcceptance.from_samples(drafts, targets, torch.zeros(5_000, dtype=torch.long))
    after = DeviceAcceptance.from_decision(drafts, targets, accepted, bonus, torch.zeros(5_000, dtype=torch.long))
    assert torch.equal(before.tokens, after.tokens) and torch.equal(before.accepted_drafts, after.accepted_drafts)


class _Tensors:
    def __init__(self, rows, temperature, top_k=V, top_p=1.0, stochastic=True):
        self.temperatures = torch.full((rows,), float(temperature))
        self.top_ks = torch.full((rows,), top_k, dtype=torch.int32)
        self.top_ps = torch.full((rows,), float(top_p))
        self.seeds = torch.arange(rows, dtype=torch.int64)
        self.offsets = torch.full((rows,), 64, dtype=torch.int64)
        self.stochastic_mask = torch.full((rows,), stochastic)


@pytest.mark.parametrize("policy", [dict(temperature=0.0, stochastic=False), dict(temperature=1.0, top_k=3),
                                    dict(temperature=1.0, top_p=0.9)])
def test_greedy_and_filtered_rows_keep_exact_match(policy):
    rows = 64
    target, draft = _logits(11)
    g = torch.Generator().manual_seed(12)
    drafts = torch.randint(0, V, (rows, G), generator=g)
    targets = torch.randint(0, V, (rows, G + 1), generator=g)
    got = verification.verify(drafts, draft.expand(rows, G, V), targets, target.expand(rows, G + 1, V),
                              torch.zeros(rows, dtype=torch.long), _Tensors(rows, **policy),
                              uniforms=lambda s, o: torch.rand(o.shape, generator=g, dtype=torch.float64))
    want = DeviceAcceptance.from_samples(drafts, targets, torch.zeros(rows, dtype=torch.long))
    assert torch.equal(got.tokens, want.tokens) and torch.equal(got.accepted_drafts, want.accepted_drafts)


def test_verify_draws_its_uniforms_from_streams_the_sampler_leaves_unused():
    rows = 4
    target, draft = _logits(13)
    asked = []

    def uniforms(seeds, offsets):
        asked.append(offsets.clone())
        return torch.full(offsets.shape, 0.5, dtype=torch.float64)

    verification.verify(torch.zeros(rows, G, dtype=torch.long), draft.expand(rows, G, V),
                        torch.zeros(rows, G + 1, dtype=torch.long), target.expand(rows, G + 1, V),
                        torch.zeros(rows, dtype=torch.long), _Tensors(rows, 1.0), uniforms=uniforms)
    from resin.backend.sampling import SAMPLING_OFFSET_STRIDE
    base = 64 + SAMPLING_OFFSET_STRIDE * torch.arange(G)
    assert torch.equal(asked[0][0], base + verification.ACCEPT_STREAM)
    assert torch.equal(asked[1][0], base + verification.RESIDUAL_STREAM)


def test_the_rule_is_exact_unless_asked(monkeypatch):
    monkeypatch.delenv(verification.RULE_ENV, raising=False)
    assert verification.rule() == "exact"
    monkeypatch.setenv(verification.RULE_ENV, "rejection")
    assert verification.rule() == "rejection"
    monkeypatch.setenv(verification.RULE_ENV, "sometimes")
    with pytest.raises(ValueError):
        verification.rule()
