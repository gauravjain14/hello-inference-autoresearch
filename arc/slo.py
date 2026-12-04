"""The user's SLO held at every measured load point (docs/workload_slo.md).

spec.SLO names the limits, each optional: p90 TTFT (s), p90 inter-token latency (ms), p90 interactivity (tok/s per
user), throughput per GPU (tok/s, input + output) and cost per million tokens (input + output, at the GPU's list price,
the price the run's budget uses; the plan's usd_per_mtok_all, not its usd_per_mtok, which counts output tokens only).
A point's metrics are the load harness's (infra/launcher/points.py and arc/agentx_metrics.py); its p90 ITL is
1000 / p90 interactivity, which is how that interactivity is defined.

The gate (arc/orchestrator.py, judge) rejects a candidate that breaks the SLO at a load point where the baseline met
it, however much faster it is; a point both miss is reported and does not reject on its own. A load point with no valid
measurement misses: a limit nobody measured is not held.
"""
from __future__ import annotations

# field, label, unit, the point's value from its metrics, True when larger is better
_CHECKS = (
    ("p90_ttft", "p90 TTFT", "s", lambda p, _: p.get("p90_ttft"), False),
    ("p90_itl_ms", "p90 ITL", "ms", lambda p, _: 1000 / p["p90_intvty"] if p.get("p90_intvty") else None, False),
    ("p90_intvty", "p90 interactivity", "tok/s/user", lambda p, _: p.get("p90_intvty"), True),
    ("tput_per_gpu", "throughput", "tok/s/GPU", lambda p, _: p.get("tput_per_gpu"), True),
    ("usd_per_mtok_all", "cost", "$/Mtok", lambda p, usd_h: usd_h / (p["tput_per_gpu"] * 3600) * 1e6
     if p.get("tput_per_gpu") else None, False),
)


def _show(field: str, label: str, unit: str, v: float, limit: float, worse: str) -> str:
    if field == "usd_per_mtok_all":
        return f"{label} ${v:.3g} per million tokens {worse} ${limit:g}"
    if field == "tput_per_gpu":
        return f"{label} {v:,.0f} {unit} {worse} {limit:,.0f}"
    if field == "p90_intvty":
        return f"{label} {v:.3g} {unit} {worse} {limit:g}"
    return f"{label} {v:.3g} {unit} {worse} {limit:g} {unit}"


def misses(point: dict, slo: dict, usd_per_gpu_h: float) -> list[str]:
    """Each SLO limit the point misses, in words; a limit whose metric the point lacks is missed (not measured), and a
    point the load harness called invalid (failed requests, a replay off its timestamps) misses them all."""
    if point.get("valid") is False:
        return [f"not a valid measurement ({point.get('invalid_reason') or 'the load harness failed'})"]
    out = []
    for field, label, unit, value, higher in _CHECKS:
        limit = slo.get(field)
        if limit is None:
            continue
        v = value(point, usd_per_gpu_h)
        if v is None:
            out.append(f"{label} not measured")
        elif (v < limit) if higher else (v > limit):
            out.append(_show(field, label, unit, v, limit, "<" if higher else ">"))
    return out


def gate(points: list[dict], base_points: list[dict], slo: dict, usd_per_gpu_h: float) -> dict:
    """The SLO at each of a candidate's load points against the baseline's. broken: points the baseline met and the
    candidate misses or never measured (they reject it); still_missed: points both miss; no_baseline: points the
    candidate misses and the baseline never measured; now_met: points only the candidate meets."""
    held = any(v is not None for v in slo.values())
    out = {"held": held, "broken": [], "still_missed": [], "no_baseline": [], "now_met": [], "points": []}
    if not held:
        return out
    cand, base = {p.get("conc"): p for p in points}, {p.get("conc"): p for p in base_points}
    for c in [*cand, *(c for c in base if c not in cand)]:
        m = misses(cand[c], slo, usd_per_gpu_h) if c in cand else ["not measured"]
        bm = misses(base[c], slo, usd_per_gpu_h) if c in base else None
        if m:
            where = "no_baseline" if bm is None else "still_missed" if bm else "broken"
            out[where] += [f"c{c}: {x}" for x in m]
        elif bm:
            out["now_met"].append(c)
        out["points"].append({"conc": c, "met": not m, "misses": m, "baseline_met": None if bm is None else not bm})
    return out


_SAY = {"p90_ttft": "p90 TTFT <= {:g} s", "p90_itl_ms": "p90 ITL <= {:g} ms",
        "p90_intvty": "p90 interactivity >= {:g} tok/s/user", "tput_per_gpu": "throughput >= {:,.0f} tok/s/GPU",
        "usd_per_mtok_all": "cost <= ${:g} per million tokens"}


def describe(target: dict, where: bool = True) -> str:
    """A target (or, with where False, an SLO) in words, e.g. 'p90 TTFT <= 2 s, throughput >= 3,000 tok/s/GPU at
    c16'."""
    said = ", ".join(_SAY[f].format(target[f]) for f, *_ in _CHECKS if target.get(f) is not None)
    if not where:
        return said
    return said + (f" at c{target['conc']}" if target.get("conc") else " at any measured load")


def target(points: list[dict], target: dict, usd_per_gpu_h: float) -> dict:
    """Whether measured points meet a target goal (spec.TargetPoint): at its conc, or at any point when it names none.
    at: the points that meet it; misses: what each other point misses."""
    conc = target.get("conc")
    limits = {k: v for k, v in target.items() if k != "conc" and v is not None}
    miss = {p.get("conc"): misses(p, limits, usd_per_gpu_h) for p in points if conc is None or p.get("conc") == conc}
    at = [c for c, m in miss.items() if not m]
    return {"met": bool(at), "at": at, "misses": {c: m for c, m in miss.items() if m}}
