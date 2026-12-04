"""The acceptance check's estimator (infra/bench/inkling_accept_worker.py Estimator): on distributions where the answer can
be simulated, its per-rule expected acceptance matches what each verification rule does, within statistical bounds."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

spec = importlib.util.spec_from_file_location(
    "accept_worker", Path(__file__).resolve().parents[2] / "infra" / "bench" / "inkling_accept_worker.py")
worker = importlib.util.module_from_spec(spec)
spec.loader.exec_module(worker)

V, G, ROWS = 12, 3, 4000


def _dists(seed):
    g = torch.Generator().manual_seed(seed)
    p = torch.randn(G, V, generator=g) * 1.5  # target logits per position
    q = p + torch.randn(G, V, generator=g) * 0.8  # a drafter close to it
    return p, q


class Runner:
    """Resin's rule on fixed per-position distributions: draft j and target j from ONE shared uniform, inverse CDF in
    vocabulary order. Records the measured accepted drafts per block."""

    def __init__(self, p, q, temperature, seed):
        self.p, self.q, self.t = p, q, temperature
        self.g = torch.Generator().manual_seed(seed)
        self.u = None
        self.drafts = []
        self.measured = []

    def _inverse(self, logits, u):
        if self.t == 0:
            return logits.argmax(-1)
        cdf = torch.softmax(logits / self.t, -1).double().cumsum(-1)
        return torch.searchsorted(cdf, u[:, None].double()).squeeze(-1).clamp(max=V - 1)

    def _sample(self, values, plan, step=None):
        if step is not None:
            if step == 0:
                self.u = torch.rand(ROWS, G, generator=self.g)
            x = self._inverse(values, self.u[:, step])
            self.drafts.append(x)
            return x
        targets = torch.stack([self._inverse(values[:, j], self.u[:, j]) for j in range(G)], 1)
        hit = (targets == torch.stack(self.drafts, 1)).int().cumprod(1).sum(1)
        self.measured.append(hit.double())
        self.drafts = []
        return targets


def _run(temperature, seed=0):
    p, q = _dists(seed)
    r = Runner(p, q, temperature, seed + 1)
    est = worker.Estimator(r, G)
    est.temperature = temperature
    for _ in range(3):
        for j in range(G):
            r._sample(q[j].expand(ROWS, V).clone(), None, j)
        r._sample(torch.cat([p, p[-1:]]).expand(ROWS, G + 1, V).clone(), None)
    return est.result(), 1 + torch.cat(r.measured).mean().item(), p, q


@pytest.mark.parametrize("temperature", [0.5, 1.0, 1.5])
def test_the_coupled_estimate_reproduces_resins_measured_acceptance(temperature):
    res, measured, _, _ = _run(temperature)
    c = res["coupled"]
    assert abs(c["acceptance_length"] - measured) < 4 * max(c["stderr"], 0.01), (c, measured)


@pytest.mark.parametrize("temperature", [0.5, 1.0, 1.5])
def test_the_rejection_estimate_is_the_product_of_sum_min_and_never_below_coupled(temperature):
    res, _, p, q = _run(temperature)
    pp, qq = torch.softmax(p / temperature, -1), torch.softmax(q / temperature, -1)
    alpha = torch.minimum(pp, qq).sum(-1).double()  # fixed distributions: the expectation is exact
    exact = 1 + sum(alpha[:k].prod().item() for k in range(1, G + 1))
    assert abs(res["rejection"]["acceptance_length"] - exact) < 4 * max(res["rejection"]["stderr"], 0.01)
    assert res["rejection"]["acceptance_length"] >= res["coupled"]["acceptance_length"] - 0.02
    assert res["independent"]["acceptance_length"] <= res["coupled"]["acceptance_length"] + 0.02


def test_at_temperature_zero_every_rule_is_argmax_agreement():
    res, measured, p, q = _run(0.0)
    agree = (p.argmax(-1) == q.argmax(-1)).double()
    exact = 1 + sum(agree[:k].prod().item() for k in range(1, G + 1))
    assert {res[r]["acceptance_length"] for r in worker.Estimator.RULES} == {round(exact, 4)}
    assert measured == pytest.approx(exact)
