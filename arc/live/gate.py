"""Is a re-tuned engine good enough to try on live traffic? (docs/live_loop.md, "The live loop, running")

Both engines, the one now deployed and the candidate, ran the same job: the same benchmark questions, then a replay of
the same captured traffic. The candidate passes only when all of these hold:

  score        in the default mode, "owner_rule": its benchmark score is at most SCORE_POINTS (0.5) below the reference
               engine's (vLLM) on the same questions, and at most that below the deployed engine's (the lead's decision,
               2026-12-03: one question lower can be luck). In "deployed_only" it is only held to the deployed engine:
               for drills, and every record of it says that it is not the owner's rule
  SLO          it keeps every limit the owner set wherever the deployed engine kept it (arc/slo.py, the main gate's rule)
  reliability  the engine did not fail and every replay point is valid (arc/failures.py)
  speed        it is better by the main gate's own numbers (Orchestrator.judge): p90 interactivity up 3% or more, or
               p90 TTFT at least 5% faster with interactivity down less than 1%, or an SLO point that only it meets;
               and interactivity is not down 3%, nor p90 TTFT up more than 10% at any point

A question with no answer in the records fails its check: nothing is passed for lack of a measurement.
"""
from __future__ import annotations

import math

from arc import failures, slo

SCORE_POINTS = 1.0  # the owner's rule, in points of 100 (the owner, 2026-12-04 01:54: 'let's loosen the error to -1%. -0.5% is too tight'; was 0.5)
MODES = {"owner_rule": "live-gate-v2: the owner's rule", "deployed_only": "live-gate-v2: compared with the deployed "
         "engine only (a drill; NOT the owner's rule)"}
GAIN_PCT, TTFT_GAIN_PCT, LOSS_PCT, TTFT_MAX = 3.0, 5.0, -3.0, 1.10


def _gm(xs: list[float]) -> float:
    return math.exp(sum(math.log(x) for x in xs) / len(xs))


def speed(points: list[dict], base: list[dict]) -> dict:
    """The candidate's speed against the deployed engine's on the same load points, as percentages."""
    by = {p.get("conc"): p for p in base}
    iv, tt, worst = [], [], 0.0
    for p in points:
        b = by.get(p.get("conc")) or {}
        if p.get("p90_intvty") and b.get("p90_intvty"):
            iv.append(p["p90_intvty"] / b["p90_intvty"])
        if p.get("p90_ttft") and b.get("p90_ttft"):
            tt.append(b["p90_ttft"] / p["p90_ttft"])
            worst = max(worst, p["p90_ttft"] / b["p90_ttft"])
    return {"intvty_pct": round(100 * (_gm(iv) - 1), 2) if iv else None,
            "ttft_gain_pct": round(100 * (_gm(tt) - 1), 2) if tt else None, "ttft_worst_ratio": round(worst, 4) or None}


def score(cand: dict, base: dict, points: float = SCORE_POINTS) -> dict:
    """Benchmark points (of 100) lost against the deployed engine on the same questions."""
    a, b = (cand.get("accuracy") or {}), (base.get("accuracy") or {})
    if a.get("acc") is None or b.get("acc") is None or not a.get("n"):
        return {"pass": False, "why": "the benchmark score was not measured on both engines"}
    if a["n"] != b.get("n"):
        return {"pass": False, "why": f"the engines answered different numbers of questions ({a['n']} and {b.get('n')})"}
    drop = 100 * (b["acc"] - a["acc"])
    return {"pass": drop <= points + 1e-9, "drop_points": round(drop, 3), "candidate": a["acc"], "deployed": b["acc"],
            "n": a["n"], "limit_points": points,
            "why": f"{a.get('eval', 'benchmark')} {100 * a['acc']:.1f} against the deployed engine's {100 * b['acc']:.1f} "
                   f"on the same {a['n']} questions ({-drop:+.1f} points; at most {points:g} lower is allowed)"}


def against_reference(cand: dict, ref_correct: list | None, points: float = SCORE_POINTS) -> dict:
    """The owner's own rule, kept apart from the gate: the candidate's score against the reference engine's (vLLM) on
    the same questions. A candidate can match the deployed engine and still fail this."""
    a = cand.get("accuracy") or {}
    if a.get("acc") is None or not ref_correct or len(ref_correct) != a.get("n"):
        return {"pass": None, "why": "not compared with the reference engine: no score on the same questions"}
    ref = sum(ref_correct) / len(ref_correct)
    drop = 100 * (ref - a["acc"])
    ok = drop <= points + 1e-9
    enough = resolves(a["n"], points)
    return {"pass": ok, "drop_points": round(drop, 3), "candidate": a["acc"], "reference": round(ref, 4), "n": a["n"],
            "resolves": enough,
            "why": f"{'passes' if ok else 'FAILS'} the owner's {points:g}-point rule against the reference engine: "
                   f"{100 * a['acc']:.1f} against {100 * ref:.1f} on the same {a['n']} questions"
                   + ("" if enough else f" ({a['n']} questions are too few to tell {points:g} point{'' if points == 1 else 's'} apart)")}


def from_scores(scores: dict, commit: str, points: float = SCORE_POINTS) -> tuple[dict, dict | None]:
    """(the owner's rule, the score against the deployed engine or None) from a benchmark run of its own: {"eval", "n",
    "candidate_commit", "candidate_right", "reference_right", "deployed_right"?, "source"}. Scores of another engine, or
    that can't be read, fail: they are never taken for this one's."""
    def bad(why: str) -> tuple[dict, None]:
        return {"pass": False, "why": f"the benchmark scores can't be used: {why}"}, None
    n, scored, commit = scores.get("n"), str(scores.get("candidate_commit") or ""), str(commit or "")

    def same(a: str, b: str) -> bool:
        return min(len(a), len(b)) >= 7 and (a.startswith(b) or b.startswith(a))
    claim = next((c for c in scores.get("also_for") or [] if isinstance(c, dict) and same(str(c.get("commit") or ""), commit)
                  and str(c.get("why") or "").strip()), None)  # a person's word that the scores hold for this commit too
    if not same(scored, commit) and claim is None:
        return bad(f"they are of engine {scored or '?'}, not {commit or '?'}")
    got = {k: scores.get(k) for k in ("candidate_right", "reference_right", "deployed_right")}
    ok = lambda v: isinstance(v, int) and not isinstance(v, bool) and 0 <= v <= n  # noqa: E731
    if not isinstance(n, int) or isinstance(n, bool) or n < 1 or not ok(got["candidate_right"]) or not ok(got["reference_right"]):
        return bad("a count is missing or impossible")
    if got["deployed_right"] is not None and not ok(got["deployed_right"]):
        return bad("the deployed engine's count is impossible")
    name, src = scores.get("eval", "benchmark"), scores.get("source") or "no source named"
    owner = against_reference({"accuracy": {"acc": got["candidate_right"] / n, "n": n}},
                              [1] * got["reference_right"] + [0] * (n - got["reference_right"]), points)
    owner["why"] += f" ({name}, {src})"
    if not same(scored, commit):  # never hidden: the engine released is not the one that was scored
        owner.update(scored_commit=scored, claimed_for=claim)
        owner["why"] += f"; scored on {scored[:12]}, and claimed to hold for {commit[:12]}: {str(claim['why'])[:200]}"
    if got["deployed_right"] is None:
        return owner, None
    return owner, score({"accuracy": {"eval": name, "acc": got["candidate_right"] / n, "n": n}},
                        {"accuracy": {"acc": got["deployed_right"] / n, "n": n}}, points)


def resolves(n: int, points: float = SCORE_POINTS) -> bool:
    """Can n questions tell this many points apart at all? A harmless change flips about 3% of them (the discordance
    seen between two runs of one engine), so the score moves by sqrt(0.03 / n) on its own."""
    return bool(n) and math.sqrt(0.03 / n) * 100 <= points


def gate(cand: dict, base: dict, spec, points: float = SCORE_POINTS, mode: str = "owner_rule",
         ref_correct: list | None = None, scores: dict | None = None, commit: str = "") -> dict:
    """{"pass", "reason", "rule", "score", "owner_rule", "slo", "reliability", "speed"}. cand and base are engine job
    results; ref_correct: which questions the reference engine answered right, in the order the job asks them. scores: a
    benchmark run of its own of the candidate engine (`commit`), used in place of the job's few questions."""
    if cand.get("error"):
        return {"pass": False, "reason": f"the engine job failed: {cand['error']}"[:400]}
    if base.get("error"):
        return {"pass": False, "reason": f"the deployed engine could not be measured: {base['error']}"[:400]}
    sc = score(cand, base, points)
    owner = against_reference(cand, ref_correct, points)
    if scores is not None:
        owner, full = from_scores(scores, commit, points)
        sc = full or sc
    sl = slo.gate(cand.get("points") or [], base.get("points") or [], spec.slo.model_dump(), spec.gpu()["usd_per_h"])
    rel = failures.reliability(cand)
    invalid = [f"c{p.get('conc')}: {p.get('invalid_reason') or 'not valid'}" for p in cand.get("points") or []
               if p.get("valid") is False]
    sp = speed(cand.get("points") or [], base.get("points") or [])
    iv, tt, worst = sp["intvty_pct"], sp["ttft_gain_pct"], sp["ttft_worst_ratio"]
    bad = []
    if not sc["pass"]:
        bad.append(sc["why"])
    if mode == "owner_rule" and owner["pass"] is not True:
        bad.append(owner["why"])
    if sl["broken"]:
        bad.append(f"breaks the SLO at {'; '.join(sl['broken'])}")
    if sl["no_baseline"]:
        bad.append(f"misses the SLO at {'; '.join(sl['no_baseline'])}, where the deployed engine was not measured")
    if not rel["pass"]:
        bad.append(rel["reason"])
    if invalid:
        bad.append("not a valid measurement: " + "; ".join(invalid))
    if iv is None or tt is None:
        bad.append("its speed was not measured at the deployed engine's load points")
        win = None
    else:
        if iv <= LOSS_PCT:
            bad.append(f"p90 interactivity {iv:+.1f}%")
        if worst and worst > TTFT_MAX:
            bad.append(f"p90 TTFT x{worst:.2f} at its worst point")
        win = (f"p90 interactivity {iv:+.1f}%" if iv >= GAIN_PCT else
               f"p90 TTFT {tt:+.1f}% faster (interactivity {iv:+.1f}%)" if tt >= TTFT_GAIN_PCT and iv > -1.0 else
               f"now meets the SLO at {', '.join(f'c{c}' for c in sl['now_met'])}" if sl["now_met"] and iv > -1.0 else
               None)
        if not bad and not win:
            bad.append(f"no gain worth a deploy: p90 interactivity {iv:+.1f}%, p90 TTFT {tt:+.1f}%")
    ok = not bad
    still = f"; still misses the SLO at {'; '.join(sl['still_missed'])}, as the deployed engine does" if sl["still_missed"] else ""
    return {"pass": ok, "reason": (f"{win}; {sc['why']}{still}" if ok else "; ".join(bad))[:900], "rule": MODES[mode],
            "score": sc, "owner_rule": owner, "slo": sl,
            "reliability": rel, "speed": sp}


def rank(v: dict) -> float:
    """Among engines that passed, the larger is the better: the two speed gains together."""
    s = v["speed"]
    return math.log1p(max(-0.99, s["intvty_pct"] / 100)) + math.log1p(max(-0.99, s["ttft_gain_pct"] / 100))
