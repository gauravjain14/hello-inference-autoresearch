"""The closed loop over GPU layouts: predict, pick, try, measure, write down the miss, re-fit, choose again (docs/decide.md).

    loop = LayoutLoop(terms, gpus, shape, conc, current, measure, budget_usd=..., emit=...)
    out = loop.run()

`measure(layout)` runs one trial and returns what was measured:
    {"prompt_1_s", "prompt_4_s", "prompt_tokens", "decode_1_ms", "decode_4_ms", "tok_s_gpu"}

Rules, so the loop can neither waste GPU time nor get stuck on its first idea:
  - the layout running now is measured first: every prediction is compared against something real
  - it tries the untried layout with the largest expected improvement on the best measured one, and only when that
    improvement is worth a trial (MIN_IMPROVE). The expected improvement counts how unsure the prediction is
  - a layout predicted far worse is skipped with the numbers, and is predicted again after every measurement. When the
    re-fitted model changes its mind, the layout is revisited, and the record says so
  - every miss is written down: predicted, measured, error. A miss outside the error band widens the band
  - it stops when no untried layout is worth a trial, or when the tries or the money run out
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, replace

import numpy as np

from arc import decide
from arc.planner import steps

START_BAND = 25.0  # percent: the error band before anything was measured on this engine
MIN_BAND = 10.0
MIN_IMPROVE = 1.5  # percent: a trial must be expected to improve on the best measured layout by this much


def improvement(p: float, band_pct: float, best: float) -> float:
    """The improvement (percent of `best`) to expect from a layout predicted at `p`, when the error is a bell curve and the
    band is two standard deviations. A layout predicted a little worse but very unsure can still be worth a try."""
    sd = max(1e-9, p * band_pct / 200)
    z = (p - best) / sd
    pdf, cdf = math.exp(-z * z / 2) / math.sqrt(2 * math.pi), 0.5 * (1 + math.erf(z / math.sqrt(2)))
    return 100 * ((p - best) * cdf + sd * pdf) / best


@dataclass
class Tried:
    key: str
    name: str
    predicted: float
    measured: float
    err_pct: float
    inside_band: bool
    band_pct: float


class LayoutFailed(Exception):
    """A layout that could not be measured: refused before any GPU work, or the engine failed on it."""


class LayoutLoop:
    def __init__(self, terms: steps.Terms, gpus: int, shape, conc: int, current: steps.Layout, measure, emit=None,
                 max_tries: int = 6, budget_usd: float = 200.0, trial_usd: float = decide.TRIAL_USD, pool_gb: float = 35.58,
                 kv: float = 1584.0, options: list | None = None):
        self.terms = self.prior = terms
        self.gpus, self.shape, self.conc, self.current = gpus, shape, conc, current
        self.measure, self.emit = measure, emit or (lambda kind, **kw: None)
        self.max_tries, self.budget, self.trial_usd, self.pool, self.kv = max_tries, budget_usd, trial_usd, pool_gb, kv
        self.options = options or _one_per_layout(decide.all_layouts(gpus, kernels=current.kernels))
        if decide.layout_key(current) not in {decide.layout_key(g) for g in self.options}:
            self.options = [current, *self.options]
        self.rows: list[dict] = []  # prompt times measured on this engine
        self.dec: list[dict] = []  # decode steps measured on this engine
        self.scale: list[float] = []  # measured / predicted AgentX speed, per trial
        self.tried: dict[str, Tried] = {}
        self.failed: dict[str, str] = {}  # layouts that could not be measured, and why: never tried again
        self.ineligible: dict[str, str] = {}  # measured, but the gate refused them: their speed teaches, they can't win
        self.skipped: dict[str, str] = {}  # layouts now left out, and why
        self.ever_skipped: set[str] = set()
        self.band = START_BAND
        self.usd = 0.0

    # ---- predict -------------------------------------------------------------------------------------------------
    def factor(self) -> float:
        """How far the AgentX speed has been from the prediction so far, with a light pull to 1 (no correction)."""
        return math.exp(sum(math.log(x) for x in self.scale) / (len(self.scale) + 1)) if self.scale else 1.0

    def raw(self, g: steps.Layout) -> float:
        return decide.predict_layout(self.terms, g, self.shape, self.conc, self.pool, self.kv)["tok_s_gpu"]

    def predict(self, g: steps.Layout) -> float:
        """Tokens per second per GPU: what was measured when it was, else the model times the correction so far."""
        k = decide.layout_key(g)
        return self.tried[k].measured if k in self.tried else self.raw(g) * self.factor()

    def thrash(self, g: steps.Layout) -> bool:
        return steps.cache(g, int(self.shape.isl), self.conc, self.pool, self.kv, self.shape.prefix_hit).thrash

    # ---- choose --------------------------------------------------------------------------------------------------
    def rank(self) -> list[tuple[steps.Layout, float]]:
        return sorted(((g, self.predict(g)) for g in self.options), key=lambda x: -x[1])

    def best(self) -> Tried:
        return max((t for t in self.tried.values() if t.key not in self.ineligible), key=lambda t: t.measured)

    def choose(self, n: int) -> steps.Layout | None:
        """The next layout to try, or None when nothing untried could beat the best measured one. Writes the round."""
        ranked = self.rank()
        best = self.best()
        before = dict(self.skipped)
        pick, pick_ei, skips, revisited = None, 0.0, {}, []
        for g, p in ranked:
            k = decide.layout_key(g)
            if k in self.tried or k in self.failed:
                continue
            ei = improvement(p, self.band, best.measured)
            if ei < MIN_IMPROVE:
                times = best.measured / max(p, 1e-9)
                why = (f"skipped: predicted {times:.1f}x slower than {best.name} (error band {self.band:.0f}%)" if times >= 1.05 else
                       f"skipped: expected to improve on {best.name} by only {ei:.1f}%, not worth a trial")
                if self.thrash(g):
                    why += "; the saved conversations do not fit in memory"
                skips[k] = why
            elif ei > pick_ei:
                pick, pick_ei = g, ei
        for k in before:
            if k not in skips and k not in self.tried and k not in self.failed:
                revisited.append(k)
        self.skipped = skips
        self.ever_skipped |= set(skips)
        self.emit("choice", round=n, pick=decide.layout_key(pick) if pick else None,
                  predicted={decide.layout_key(g): round(p) for g, p in ranked}, band_pct=round(self.band, 1),
                  best_measured={"layout": best.key, "tok_s_gpu": round(best.measured)}, skipped=skips, revisited=revisited,
                  summary=(f"round {n}: try {decide.layout_key(pick)}, predicted {self.predict(pick):,.0f}, expected to improve "
                           f"on the best by {pick_ei:.1f}%" if pick else
                           f"round {n}: stop, no untried layout is worth a trial") +
                          (f"; back on the list: {', '.join(revisited)}" if revisited else "") + f"; {len(skips)} skipped")
        return pick

    # ---- try, measure, learn -------------------------------------------------------------------------------------
    def attempt(self, g: steps.Layout, n: int) -> Tried | None:
        k = decide.layout_key(g)
        predicted = self.raw(g) * self.factor()
        raw = self.raw(g)
        self.emit("try", round=n, layout=k, predicted=round(predicted), band_pct=round(self.band, 1),
                  usd=self.trial_usd, summary=f"round {n}: trying {k}, predicted {predicted:,.0f} tokens per second per GPU")
        self.usd += self.trial_usd
        try:
            m = self.measure(g)
        except LayoutFailed as e:
            if n == 0:
                raise  # the layout running now must be measurable: there is nothing to compare against
            self.failed[k] = str(e)
            self.emit("failed", round=n, layout=k, predicted=round(predicted), reason=str(e),
                      summary=f"round {n}: {k} could not be measured: {e}"[:300])
            return None
        predicted, raw = float(predicted), float(raw)  # plain numbers: the ledger stores what it is given
        err = float(100 * (predicted / m["tok_s_gpu"] - 1))
        inside = bool(abs(err) <= self.band)
        t = Tried(k, g.name, predicted, float(m["tok_s_gpu"]), err, inside, float(self.band))
        self.tried[k] = t
        if m.get("eligible") is False:
            self.ineligible[k] = str(m.get("why") or "the gate refused it")
        self.learn(g, m, raw)
        self.emit("miss", round=n, layout=k, predicted=round(predicted), measured=round(t.measured), err_pct=round(err, 1),
                  inside_band=inside, band_pct=round(self.band, 1), terms=_terms(self.terms),
                  factor=round(self.factor(), 3), gate=m.get("verdict"), refused=self.ineligible.get(k),
                  summary=f"round {n}: {k} measured {t.measured:,.0f}, predicted {predicted:,.0f} ({err:+.0f}%), "
                          f"{'inside' if inside else 'outside'} the {t.band_pct:.0f}% band; model re-fitted on "
                          f"{len(self.tried)} measured layout(s)"
                          + (f"; the gate refused it: {self.ineligible[k]}"[:160] if k in self.ineligible else ""))
        return t

    def learn(self, g: steps.Layout, m: dict, raw: float) -> None:
        """Re-fit the model's terms from everything measured on this engine."""
        geo = {"gpus": g.gpus, "groups": g.groups, "per_request": g.per_request}
        base = {"layout": g.name, "chunk": g.chunk, "kernels": g.kernels, "geometry": geo, "own": True}
        for n, key in ((1, "prompt_1_s"), (4, "prompt_4_s")):
            if m.get(key):
                self.rows.append({**base, "tokens": m.get("prompt_tokens", 100_000), "n": n, "measured_s": m[key]})
        for r, key in ((1, "decode_1_ms"), (4, "decode_4_ms")):
            if m.get(key):
                self.dec.append({**base, "rows": r, "measured_ms": m[key]})
        self.terms = steps.fit(self.rows, self.dec, start=self.prior)
        self.terms = replace(self.terms, **{k: float(v) for k, v in vars(self.terms).items() if isinstance(v, np.floating)})
        # the AgentX correction: each measured layout against what the re-fitted model now says for it
        self.scale = [x.measured / max(1e-9, self.raw(self._by_key(x.key))) for x in self.tried.values()]
        errs = [abs(math.log(max(1e-9, self.raw(self._by_key(x.key)) * self.factor()) / x.measured)) for x in self.tried.values()]
        last = [x.err_pct for x in self.tried.values()][1:]  # the first layout is the one running now
        blind = max((abs(e) for e in last), default=START_BAND)
        # the error band: what the re-fitted model still misses, and half of the largest miss it made before seeing a result
        self.band = float(max(MIN_BAND, 200 * (sum(e * e for e in errs) / len(errs)) ** 0.5, min(60.0, 0.5 * blind)))

    def _by_key(self, key: str) -> steps.Layout:
        return next(g for g in self.options if decide.layout_key(g) == key)

    def run(self) -> dict:
        self.emit("start", options=[decide.layout_key(g) for g in self.options], terms=_terms(self.terms),
                  max_tries=self.max_tries, budget_usd=self.budget,
                  summary=f"{len(self.options)} layouts to choose from, at most {self.max_tries} tries and ${self.budget:.0f}")
        self.attempt(self.current, 0)  # what runs now, measured: the ground every prediction stands on
        why = None
        for n in range(1, self.max_tries + 1):
            g = self.choose(n)
            if g is None:
                why = "no untried layout is worth a trial"
                break
            if self.usd + self.trial_usd > self.budget:
                why = f"the ${self.budget:.0f} budget is used"
                break
            self.attempt(g, n)
        best = self.best()
        out = {"best": best.key, "best_tok_s_gpu": best.measured, "now_tok_s_gpu": self.tried[decide.layout_key(self.current)].measured,
               "tries": [asdict(t) for t in self.tried.values()], "skipped": self.skipped, "failed": self.failed, "ineligible": self.ineligible,
               "untried": [decide.layout_key(g) for g in self.options if decide.layout_key(g) not in self.tried],
               "usd": self.usd, "why_stopped": why or f"{self.max_tries} tries used"}
        self.emit("stop", **out, summary=f"stopped: {out['why_stopped']}; best {best.key} at {best.measured:,.0f} "
                                         f"({100 * (best.measured / out['now_tok_s_gpu'] - 1):+.0f}% on what ran)")
        return out


def _one_per_layout(gs: list) -> list:
    """Every layout, with one saved point per reply and, for the widest chunk, frequent saved points (the case that can
    outgrow memory)."""
    return [g for g in gs if g.checkpoint is None or (g.chunk == 8192 and g.checkpoint == 8192)]


def _terms(t: steps.Terms) -> dict:
    return {k: round(v, 3) for k, v in asdict(t).items() if isinstance(v, float)}


# ---- a mock engine -------------------------------------------------------------------------------------------------
class MockEngine:
    """An engine whose true speed is planted: the loop only sees what it 'measures'. NOISE: run-to-run noise, the same each
    time for one layout."""
    NOISE = 0.02

    def __init__(self, true: steps.Terms, shape, conc: int, pool_gb: float = 35.58, kv: float = 1584.0, agentx_x: float = 1.0,
                 slow: dict | None = None, noise: float = NOISE):
        self.true, self.shape, self.conc, self.pool, self.kv = true, shape, conc, pool_gb, kv
        self.agentx_x, self.slow, self.noise, self.calls = agentx_x, slow or {}, noise, []

    def _wobble(self, key: str, what: str) -> float:
        import hashlib
        h = int(hashlib.sha256(f"{key}|{what}".encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
        return 1 + self.noise * (2 * h - 1)

    def truth(self, g: steps.Layout) -> float:
        p = decide.predict_layout(self.true, g, self.shape, self.conc, self.pool, self.kv)["tok_s_gpu"]
        return p * self.agentx_x / self.slow.get(g.name, 1.0)

    def __call__(self, g: steps.Layout) -> dict:
        k = decide.layout_key(g)
        self.calls.append(k)
        w = lambda what: self._wobble(k, what)  # noqa: E731
        return {"prompt_tokens": 100_000, "prompt_1_s": steps.prompt_s(self.true, g, 100_000, 1) * w("p1"),
                "prompt_4_s": steps.prompt_s(self.true, g, 100_000, 4) * w("p4"),
                "decode_1_ms": steps.decode_step_ms(self.true, g, 1) * w("d1"),
                "decode_4_ms": steps.decode_step_ms(self.true, g, 4) * w("d4"), "tok_s_gpu": self.truth(g) * w("ax")}
