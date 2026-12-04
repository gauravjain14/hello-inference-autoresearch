"""How findings weigh on planning and lever ranking.

A lever's prior comes from the most recent applicable measured result for that exact lever (by lever id) in the
run's scope: rejected x0.3, neutral x0.6, confirmed x1.5. Never a product of several results: a newer measurement
replaces older ones in the same scope. A result is not applicable when its condition no longer holds (the capability
it waited for exists: a fact with that `structured.capability` in scope, or one the caller reports), or when another
finding supersedes it. A prior never parks a lever; it only orders the work.
"""
from __future__ import annotations

from arc.kb.store import Finding, lever_id, load

FACTOR = {"rejected": 0.3, "neutral": 0.6, "confirmed": 1.5}


def relevant(limit: int = 12, **scope) -> list[Finding]:
    """Findings for a scope, most specific first (more scope keys set), then most recent."""
    out = [f for f in load() if f.matches(**scope)]
    return sorted(out, key=lambda f: (sum(1 for v in f.scope.values() if v not in ("*", None)), f.date),
                  reverse=True)[:limit]


def capabilities(findings: list[Finding] | None = None, **scope) -> set[str]:
    """Capabilities the KB records as present in a scope (facts with structured.capability)."""
    fs = findings if findings is not None else load()
    return {f.structured["capability"] for f in fs
            if f.kind == "fact" and f.structured.get("capability") and f.matches(**scope)}


def applicable(lever: str, have: set[str] | None = None, **scope) -> tuple[list[Finding], list[dict]]:
    """(results that apply, newest last; results set aside, with why) for one lever in a scope."""
    fs = load()
    caps = capabilities(fs, **scope) | set(have or ())
    lid = lever_id(lever)
    use, skipped = [], []
    for i, f in enumerate(fs):
        if f.kind != "lever_result" or lid not in f.levers or not f.matches(**scope):
            continue
        until = (f.condition or {}).get("until")
        if until and until in caps:
            skipped.append({"id": f.id, "why": f"its condition ended: {until} exists"})
            continue
        use.append((f.date, i, f))
    return [f for _, _, f in sorted(use, key=lambda x: (x[0], x[1]))], skipped


def lever_prior(lever: str, have: set[str] | None = None, **scope) -> tuple[float, list[dict]]:
    """(multiplier, the finding behind it) for a lever in a scope: the most recent applicable result only.
    1.0 and [] when nothing applies."""
    use, skipped = applicable(lever, have, **scope)
    if not use:
        return 1.0, ([{"skipped": skipped}] if skipped else [])
    f = use[-1]
    return FACTOR.get(f.effect["verdict"], 1.0), [{
        "id": f.id, "verdict": f.effect["verdict"], "claim": f.claim, "condition": f.condition,
        "evidence": f.evidence, "confidence": f.confidence, "date": f.date,
        "older": [g.id for g in use[:-1]], "skipped": skipped}]
