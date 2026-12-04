"""Targets: published numbers a run is measured against (RunSpec.targets), and how each one is judged.

A target names one metric at one load (users) of one benchmark on one machine, with its source. Its matching
measurement is the run's own point at that load, on the same benchmark, GPU type, GPU count and model. Percent of
target = measured / value when higher is better, value / measured when lower is better; a target is met at PASS_PCT.
Nothing here measures: it reads the points the run recorded."""
from __future__ import annotations

PASS_PCT = 95.0

# metric -> (the point's field, unit, which direction is better)
METRICS = {
    "total_tok_s_gpu": ("tput_per_gpu", "tok/s/GPU", "higher"),
    "output_tok_s_gpu": ("output_tput_per_gpu", "tok/s/GPU", "higher"),
    "ttft_p50_s": ("p50_ttft", "s", "lower"),
    "ttft_p90_s": ("p90_ttft", "s", "lower"),
    "itl_p50_ms": ("p50_itl_ms", "ms", "lower"),
    "itl_p90_ms": ("p90_itl_ms", "ms", "lower"),
    "interactivity_p50": ("p50_intvty", "tok/s/user", "higher"),
    "interactivity_p90": ("p90_intvty", "tok/s/user", "higher"),
    "acceptance_length": ("acceptance_length", "tokens/step", "higher"),
}


def benchmark_name(workload: dict) -> str:
    """The name a run's workload goes by in a target's benchmark.name."""
    kind, mode = workload.get("kind", "agentx"), workload.get("mode", "fast")
    if kind == "agentx":
        return "AgentX standard" if mode == "official" else "AgentX fast"
    return {"fixed": "fixed ISL/OSL", "mix": "ISL/OSL mix", "trace": "trace replay"}.get(kind, kind)


def percent(target: dict, measured: float | None) -> float | None:
    if measured is None or not measured or measured <= 0:
        return None
    v = float(target["value"])
    return round(100 * (measured / v if target["better"] == "higher" else v / measured), 1)


def evaluate(targets: list[dict], points: list[dict], *, model: str, gpu: str, count: int, workload: dict) -> list[dict]:
    """One row per target: its matching measurement and percent of target, or why no measurement matches."""
    name = benchmark_name(workload)
    rows = []
    for t in targets:
        field = METRICS[t["metric"]][0]
        why = None
        if t["model"] != model:
            why = f"the target is for {t['model']}, this run measures {model}"
        elif (t["hardware"]["gpu"], int(t["hardware"]["count"])) != (gpu, int(count)):
            why = f"the target is on {t['hardware']['count']}x {t['hardware']['gpu']}, this run on {count}x {gpu}"
        elif t["benchmark"]["name"] != name:
            why = f"the target is on {t['benchmark']['name']!r}, this run measures {name!r}"
        match = None
        if why is None:
            at = [p for p in points if int(p.get("conc") or 0) == int(t["users"]) and p.get(field) is not None]
            match = at[-1] if at else None
            if match is None:
                why = f"no point at {t['users']} users with {field} measured"
        measured = float(match[field]) if match else None
        pct = percent(t, measured)
        rows.append({"target": t, "measured": measured, "percent": pct, "met": pct is not None and pct >= PASS_PCT,
                     "point_tag": match.get("tag") if match else None, "no_match": why})
    return rows
