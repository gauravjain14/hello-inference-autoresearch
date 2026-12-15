"""Config search: tune the settings the engine and harness already expose, before agent lanes are credited
(docs/config_search.md).

A knob is one existing setting, declared once in KNOBS: where it is applied (an arc_engine.json key or an engine
environment variable), the values worth trying, whether it can change the numerics of a request (then only a run with
a fidelity gate may search it, and the adopted configuration is judged on fidelity) and its cost to change (restart or
live). `search` is budgeted successive halving over configurations near the incumbent, on short measured points of the
run's own workload; the caller supplies the measurement and its cost, so the same code runs on the mock engine and on
GPUs. Operator settings (state/operator.json, key "config_search") override every number here.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from typing import Callable

from arc import canonical, ledger


@dataclass(frozen=True)
class Knob:
    name: str  # the arc_engine.json key, or the environment variable when where == "env"
    values: tuple  # the values worth trying, default included
    default: object  # used when neither arc_engine.json nor the last measurement names a value (a mock engine's)
    numerics: bool  # can change the math applied to a request; when unsure, True (the cost is one fidelity gate)
    change: str  # "restart": the engine must start again; "live": it can change on a running server
    why: str  # what it does, and why it is (or is not) a numerics setting
    where: str = "config"  # "config" | "env"
    wired: bool = True  # the harness passes it to the engine today (infra/launcher/resin_worker.py)
    lane: str | None = None  # a lane the run's spec must have on (arc.spec.Lanes), e.g. draft tokens: specdec
    off: bool = False  # not a speed setting: searched only when the operator's settings list it under "on"


KNOBS: tuple[Knob, ...] = (
    Knob("chunk", (2048, 4096, 8192, 16384), 8192, True, "restart",
         "the prefill chunk: moving its split points changes attention's accumulation order"),
    Knob("gmu", (0.85, 0.90, 0.94), 0.90, False, "restart", "the GPU memory fraction for weights + KV pool"),
    Knob("draft_tokens", (0, 1, 2, 3, 4), 0, True, "restart",
         "speculative decoding: lossless in distribution, but the verify path runs other kernels", lane="specdec"),
    Knob("max_batch", (32, 64, 128, 256), 64, False, "restart",
         "requests that share a decode step; the fidelity oracle scores each row alone, so its numbers do not move"),
    Knob("enable_overlap", (True, False), True, False, "restart",
         "host scheduling of the next step overlaps the current one; the kernels are the same"),
    Knob("prefix_cache", (True, False), True, True, "restart",
         "a cached prefix reuses KV computed in an earlier pass with other chunk boundaries"),
    Knob("ARC_ROUTER_MODE", ("default", "fp32"), "default", True, "restart",
         "a gpt-oss fidelity probe (infra/launcher/routing_probe.py): FP32 router logits + torch.topk, which changes "
         "the experts a token picks; it is not a speed setting", where="env", off=True),
    # exposed by the engine (engine/resin/deploy/models.py create_runner), not passed through by the worker yet
    Knob("decode_batch_sizes", (), None, True, "restart",
         "CUDA-graph decode buckets: a batch padded to another bucket runs other kernel shapes", wired=False),
    Knob("decode_graph", ("full", "breakable"), "full", True, "restart",
         "the decode CUDA-graph mode", wired=False),
    Knob("expert_backend", (), None, True, "restart", "the MoE expert GEMM backend", wired=False),
)

DEFAULTS = {
    "enabled": False,  # opt-in only: avoid wasteful blind config sweeps unless explicitly enabled
    "budget_frac": 0.15,  # share of the run's remaining GPU budget the first search may spend
    "retune_budget_frac": 0.05,  # share for a search after a big merge
    "retune_gain_pct": 10.0,  # an integration that moved the metric at least this much is a big merge
    "repeats": 3,  # incumbent measurements per noise estimate, and per finalist in the confirmation
    "eta": 2,  # successive halving: each rung keeps 1/eta of the candidates and multiplies the duration by eta
    "rung0_s": 120,  # seconds per concurrency point on the first rung
    "max_rungs": 3,
    "min_gain_pct": 1.0,  # a gain below this never counts, however quiet the noise
    "ttft_slack": 1.10,  # a candidate's p90 TTFT may be at most this times the incumbent's (the judge's own limit)
    "restart_s": 300,  # engine start (load + graph capture) per point that needs a restart
    "values": {},  # knob name -> values to try instead of KNOBS'
    "off": [],  # knob names never searched
    "on": [],  # knob names declared off=True (not speed settings) to search anyway
}


def settings() -> dict:
    """The operator's config-search settings merged over DEFAULTS (read on every call)."""
    try:
        op = json.loads(canonical.state("operator.json", ledger.ROOT).read_text()).get("config_search") or {}
    except (OSError, ValueError):
        op = {}
    return {**DEFAULTS, **{k: v for k, v in op.items() if k in DEFAULTS}}


def space(knobs: tuple[Knob, ...], lane_on: Callable[[str], bool], fidelity_gate: bool,
          cfg: dict | None = None, *, max_conc: int | None = None, live_prune: bool = False) -> tuple[list[Knob], list[dict]]:
    """(the knobs to search, the refused ones with the reason). A numerics knob needs the run's fidelity gate.
    When `max_conc` / `live_prune` are passed (real GPU runs), drop values that cannot help the workload:
    max_batch above max_conc, shrinking gmu below 0.90, or turning off prefix_cache / enable_overlap."""
    cfg = cfg or settings()
    out, refused = [], []
    for k in knobs:
        vals = tuple(cfg["values"].get(k.name, k.values))
        if live_prune and k.name not in cfg["values"]:
            if k.name == "max_batch" and max_conc is not None:
                vals = tuple(v for v in vals if isinstance(v, (int, float)) and v <= max_conc)
            elif k.name == "gmu":
                vals = tuple(v for v in vals if isinstance(v, (int, float)) and v >= 0.90)
        if k.name in cfg["off"]:
            why = "turned off in the operator's settings"
        elif live_prune and k.name in ("prefix_cache", "enable_overlap") and k.name not in cfg["on"]:
            why = "turning off prefix_cache / enable_overlap regresses live workloads (operator can opt in via 'on')"
        elif k.off and k.name not in cfg["on"]:
            why = "off by default, not a speed setting (the operator's settings can turn it on)"
        elif not k.wired:
            why = "the engine exposes it but the harness does not pass it through yet"
        elif k.lane and not lane_on(k.lane):
            why = f"lane {k.lane} is off in this run's spec"
        elif k.numerics and not fidelity_gate:
            why = "it can change numerics and this run has no fidelity gate (no reference oracle)"
        elif len(vals) < 2:
            why = (f"all candidate values exceed max concurrency ({max_conc})"
                   if live_prune and k.name == "max_batch" and max_conc is not None
                   else "fewer than two values to try")
        else:
            out.append(Knob(**{**k.__dict__, "values": vals}))
            continue
        refused.append({"knob": k.name, "numerics": k.numerics, "why": why})
    return out, refused


def incumbent(knobs: list[Knob], engine_cfg: dict) -> dict:
    """The configuration the engine runs now: the values in `engine_cfg` (the last measurement's and arc_engine.json's;
    env knobs under "env"), else the knobs' defaults."""
    env = engine_cfg.get("env") or {}
    return {k.name: (env if k.where == "env" else engine_cfg).get(k.name, k.default) for k in knobs}


def overrides(knobs: list[Knob], cfg: dict) -> tuple[dict, dict]:
    """(arc_engine.json keys, engine env) that apply `cfg`; env values are strings, as the engine reads them."""
    where = {k.name: k.where for k in knobs}
    conf = {n: v for n, v in cfg.items() if where.get(n) == "config"}
    env = {n: str(v) for n, v in cfg.items() if where.get(n) == "env"}
    return conf, env


def changed(cfg: dict, base: dict) -> dict:
    return {n: v for n, v in cfg.items() if base.get(n) != v}


def numerics_changed(knobs: list[Knob], cfg: dict, base: dict) -> list[str]:
    num = {k.name for k in knobs if k.numerics}
    return sorted(n for n in changed(cfg, base) if n in num)


def point_seconds(knobs: list[Knob], prev: dict | None, cfg: dict, duration_s: float, n_points: int,
                  restart_s: float) -> float:
    """GPU seconds of one measurement: the engine start when a restart knob differs from the configuration measured
    just before (or nothing ran yet), plus the load at every concurrency point."""
    live = {k.name for k in knobs if k.change == "live"}
    restart = prev is None or any(n not in live for n in changed(cfg, prev))
    return (restart_s if restart else 0.0) + duration_s * max(1, n_points)


def score_points(points: list[dict]) -> tuple[float | None, float | None]:
    """(geomean p90 interactivity, geomean p90 TTFT) over the measured concurrency points: the judge's metric."""
    def gm(xs):
        xs = [x for x in xs if x and x > 0]
        return math.exp(sum(math.log(x) for x in xs) / len(xs)) if xs else None
    return gm([p.get("p90_intvty") for p in points]), gm([p.get("p90_ttft") for p in points])


def _key(cfg: dict) -> str:
    return json.dumps(cfg, sort_keys=True, default=str)


def neighbours(knobs: list[Knob], inc: dict) -> list[dict]:
    """Every configuration one setting away from the incumbent."""
    return [{**inc, k.name: v} for k in knobs for v in k.values if v != inc.get(k.name)]


class Search:
    """One budgeted search. measure(cfg, duration_s, rep) -> {"score", "ttft", "cost_usd"} or {"error"};
    cost(prev_cfg, cfg, duration_s) -> the estimated cost in USD of that measurement, before it starts."""

    def __init__(self, knobs: list[Knob], inc: dict, measure: Callable, cost: Callable, budget_usd: float,
                 cfg: dict | None = None, log: Callable[[dict], None] | None = None):
        self.knobs, self.inc, self.measure, self.cost = knobs, dict(inc), measure, cost
        self.budget, self.spent, self.s = float(budget_usd), 0.0, cfg or settings()
        self.points: list[dict] = []
        self.prev: dict | None = None
        self.single: dict[str, float] = {}  # setting -> its own gain on the first rung (the weakest is checked first)
        self.dropped: list[dict] = []  # settings left out of a combination: their gain in it was inside the noise
        self.log = log or (lambda rec: None)
        self.stop: str | None = None

    # ---- measuring, within the budget -------------------------------------------------------------------------
    def fits(self, cfgs: list[dict], duration_s: float, reserve: float = 0.0) -> bool:
        prev, need = self.prev, 0.0
        for c in cfgs:
            need += self.cost(prev, c, duration_s)
            prev = c
        return self.spent + need + reserve <= self.budget + 1e-9

    def point(self, cfg: dict, duration_s: float, rung: int | str) -> dict | None:
        """One measurement, or None when it would cross the budget (the search stops). `rep` counts the earlier
        measurements of the same configuration, so a repeat is a new sample of the engine's noise."""
        if not self.fits([cfg], duration_s):
            self.stop = self.stop or "budget"
            return None
        rep = sum(1 for p in self.points if p["cfg"] == cfg)
        m = self.measure(cfg, duration_s, rep)
        self.spent += float(m.get("cost_usd") or self.cost(self.prev, cfg, duration_s))
        self.prev = cfg
        p = {"cfg": cfg, "changed": changed(cfg, self.inc), "rung": rung, "duration_s": duration_s, "rep": rep,
             "score": m.get("score"), "ttft": m.get("ttft"), "error": m.get("error"), "spent_usd": round(self.spent, 4)}
        self.points.append(p)
        self.log(p)
        return p

    # ---- the search ---------------------------------------------------------------------------------------------
    def band(self, scores: list[float]) -> float:
        """The gain (percent) a candidate must beat: the incumbent's spread across repeats, at least min_gain_pct."""
        mean = sum(scores) / len(scores)
        spread = 100 * (max(scores) - min(scores)) / mean if len(scores) > 1 and mean else 0.0
        return max(float(self.s["min_gain_pct"]), spread)

    def gain(self, p: dict, inc_score: float, inc_ttft: float | None) -> float | None:
        """Percent over the incumbent, or None when the point failed or its TTFT broke the judge's limit."""
        if p is None or p["error"] or not p["score"]:
            return None
        if inc_ttft and p["ttft"] and p["ttft"] > float(self.s["ttft_slack"]) * inc_ttft:
            return None
        return 100 * (p["score"] / inc_score - 1)

    def run(self) -> dict:
        s, eta, R = self.s, max(2, int(self.s["eta"])), max(2, int(self.s["repeats"]))
        dur, rungs = float(s["rung0_s"]), max(1, int(s["max_rungs"]))
        # the confirmation's cost is held back from the screening: the incumbent and up to two finalists, R times each
        finals = 3 if any(k.numerics for k in self.knobs) else 2
        reserve = finals * R * self.cost(None, self.inc, dur * eta ** (rungs - 1))
        cands, alive = neighbours(self.knobs, self.inc), []
        if not cands:
            return self.result(None, None, "nothing to search", None)
        if not self.fits([self.inc] * R + cands[:1], dur, reserve):  # spend nothing on a search that cannot finish
            need = sum(self.cost(None, c, dur) for c in [self.inc] * R + cands[:1]) + reserve
            return self.result(None, None, f"budget: the smallest search needs ~${need:.2f}, "
                                           f"${self.budget:.2f} is available", None)
        inc = [p for p in (self.point(self.inc, dur, 0) for _ in range(R)) if p and p["score"]]
        if len(inc) < 2:
            return self.result(None, None, self.stop or "the incumbent did not measure", None)
        band = self.band([p["score"] for p in inc])
        inc_score = sum(p["score"] for p in inc) / len(inc)
        inc_ttft = next((p["ttft"] for p in inc if p["ttft"]), None)
        for rung in range(rungs):
            if rung:  # a longer rung: the incumbent measured again at the same duration as its candidates
                dur *= eta
                p = self.point(self.inc, dur, rung) if self.fits([self.inc], dur, reserve) else None
                if p is None or not p["score"]:
                    self.stop = self.stop or "budget"
                    break
                inc_score, inc_ttft = p["score"], p["ttft"] or inc_ttft
            measured = []
            for c in cands:
                if not self.fits([c], dur, reserve):
                    self.stop = "budget"
                    break
                g = self.gain(self.point(c, dur, rung), inc_score, inc_ttft)
                if g is not None:
                    measured.append((g, c))
            if rung == 0 and not self.stop:  # each setting's best value above the noise, combined: one more candidate
                combo = self.combine(measured, band)
                # held back too: leaving out each of its settings, and each of its speed-only part's, R times
                need = self.checks(combo) * R * self.cost(None, self.inc, float(s["rung0_s"]) * eta ** (rungs - 1)) \
                    if combo else 0.0
                if combo and self.fits([combo], dur, reserve + need):
                    reserve += need
                    g = self.gain(self.point(combo, dur, rung), inc_score, inc_ttft)
                    if g is not None:
                        measured.append((g, combo))
            if not measured and alive:  # the budget ended this rung before it measured anything: keep the last one
                break
            above = sorted((m for m in measured if m[0] > band), key=lambda m: -m[0])
            alive = above[:max(1, math.ceil(len(above) / eta))]
            if not alive:
                return self.result(None, None, self.stop or "no setting beats the incumbent by more than the noise",
                                   band)
            if self.stop or len(alive) == 1:
                break
            cands = [c for _, c in alive]
        self.stop = self.stop or ("one candidate left" if len(alive) == 1 else "last rung")
        return self.confirm(alive[0][1], band, dur, R)

    def combine(self, measured: list[tuple[float, dict]], band: float) -> dict | None:
        """The incumbent with each setting at its best value above the noise, when two or more settings have one."""
        best: dict[str, tuple[float, object]] = {}
        for g, c in measured:
            (n, v), = changed(c, self.inc).items()
            if g > band and g > best.get(n, (-1e9, None))[0]:
                best[n] = (g, v)
        self.single = {n: g for n, (g, _) in best.items()}
        return {**self.inc, **{n: v for n, (_, v) in best.items()}} if len(best) >= 2 else None

    def speed_only(self, cfg: dict) -> dict:
        """`cfg` with every numerics setting back at the incumbent's value."""
        num = {k.name for k in self.knobs if k.numerics}
        return {n: (self.inc[n] if n in num else v) for n, v in cfg.items()}

    def checks(self, combo: dict) -> int:
        """How many left-out configurations prune() measures at least, for a combination and its speed-only part."""
        n, m = len(changed(combo, self.inc)), len(changed(self.speed_only(combo), self.inc))
        return n + (m if 1 < m < n else 0)

    def prune(self, cfg: dict, ps: list[dict], band: float, dur: float, R: int) -> tuple[dict, list[dict]] | None:
        """A combination's settings must each earn their place: it is measured again without each one (weakest first),
        and a setting whose removal costs no more than the noise is left out, after which the rest are checked again
        against what remains. The whole combination's gain says nothing about its weakest part, and two settings can
        share one gain. Returns the configuration and its measurements, or None when the check could not finish:
        nothing unproven is adopted."""
        def mean(xs):
            return sum(p["score"] for p in xs) / len(xs)

        kept: set[str] = set()
        while len(changed(cfg, self.inc)) > 1:
            n = min((x for x in changed(cfg, self.inc) if x not in kept), default=None,
                    key=lambda x: self.single.get(x, 0.0))
            if n is None:
                break
            less, got, gain, noise = {**cfg, n: self.inc[n]}, [], 0.0, band
            for _ in range(R):
                p = self.point(less, dur, "check")
                if p is None or p["error"] or not p["score"]:
                    return None
                got.append(p)
                gain = 100 * (mean(ps) / mean(got) - 1)
                noise = max(band, self.band([x["score"] for x in ps]), self.band([x["score"] for x in got]))
                if gain > 2 * noise:  # the noise can take back at most one band: no more repeats needed
                    break
            if gain > noise:
                kept.add(n)
            else:
                self.dropped.append({"setting": n, "value": cfg[n], "of": changed(cfg, self.inc),
                                     "gain_pct": round(gain, 2), "noise_pct": round(noise, 2)})
                cfg, ps, kept = less, got, set()
        return cfg, ps

    def confirm(self, win: dict, band: float, dur: float, R: int) -> dict:
        """The winner, and (when it changes a numerics setting) its speed-only part, against the incumbent: interleaved
        repeats at the last duration. Adopted only when the mean gain beats the noise band, with every setting of a
        combination shown to add more than the noise (prune)."""
        finalists = [win]
        speed = self.speed_only(win)
        if speed != win and changed(speed, self.inc):
            finalists.append(speed)
        runs: dict[str, list[dict]] = {_key(c): [] for c in [self.inc] + finalists}
        for _ in range(R):
            for c in [self.inc] + finalists:
                p = self.point(c, dur, "confirm")
                if p is not None and p["score"]:
                    runs[_key(c)].append(p)
        inc = runs[_key(self.inc)]
        if len(inc) < 2:
            return self.result(None, None, "budget: no confirmation", band)
        band = max(band, self.band([p["score"] for p in inc]))
        base = sum(p["score"] for p in inc) / len(inc)
        base_ttft = next((p["ttft"] for p in inc if p["ttft"]), None)

        def verdict(c: dict, ps: list[dict]) -> dict | None:
            if len(ps) < 2 or (base_ttft and any(p["ttft"] and p["ttft"] > float(self.s["ttft_slack"]) * base_ttft
                                                 for p in ps)):
                return None
            g = 100 * (sum(p["score"] for p in ps) / len(ps) / base - 1)
            return {"cfg": c, "gain_pct": round(g, 2)} if g > band else None

        ok = []
        for c in finalists:
            got = verdict(c, runs[_key(c)])
            if got and len(changed(c, self.inc)) > 1:
                pruned = self.prune(c, runs[_key(c)], band, dur, R)
                got = verdict(*pruned) if pruned else None
                if pruned is None:
                    self.stop = "a combination's settings could not all be checked" + (
                        f" ({self.stop})" if self.stop else "")
            ok.append(got)
        win_ok = ok[0]
        speed_ok = ok[1] if len(ok) > 1 else None
        if win_ok and speed_ok and win_ok["cfg"] == speed_ok["cfg"]:  # the pruned winner has no numerics setting left
            speed_ok = None
        return self.result(win_ok, speed_ok, self.stop or "confirmed", band)

    def result(self, win: dict | None, speed: dict | None, stop: str, band: float | None) -> dict:
        return {"incumbent": self.inc, "winner": win, "speed_only": speed, "stop": stop,
                "noise_pct": None if band is None else round(band, 2), "spent_usd": round(self.spent, 4),
                "budget_usd": round(self.budget, 4), "points": self.points, "dropped": self.dropped,
                "numerics": numerics_changed(self.knobs, win["cfg"], self.inc) if win else []}
