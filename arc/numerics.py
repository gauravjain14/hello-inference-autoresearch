"""Lossy numerics: what a candidate's declared numerics narrow, and the gate's rule for it (docs/quantization.md).

The worker records the runner's numerics as {"weights": <label>, "kv_cache": <label>}. A candidate narrows numerics
when an entry has fewer bits than the accepted engine's, or changes to a label this module cannot read. The owner's
`fidelity.lossy` decides what happens next: off, the candidate is rejected; on, its benchmark scores are the bar, as for
every candidate (arc/accuracy.py). Its KL is reported; over `fidelity.lossy_kl_budget`, when the owner sets one, an
alert says so and nothing is rejected for it.
"""
from __future__ import annotations

import re

# Format names by width, narrowest first: a mixed label ("modelopt-fp8-nvfp4") takes its narrowest part.
_BITS = ((4, ("fp4", "nvfp4", "mxfp4", "int4", "w4a16", "w4a8")),
         (8, ("fp8", "mxfp8", "int8", "e4m3", "e5m2", "w8a8", "w8a16")),
         (16, ("bf16", "bfloat16", "fp16", "float16", "half")),
         (32, ("fp32", "float32")))
QUANT_LANE = "quant"  # gate requests from this lane are lossy whatever the record says


def bits(label: str | None) -> int | None:
    """Bits of the narrowest format a numerics label names; None when it names none."""
    if not label:
        return None
    parts = set(re.split(r"[^a-z0-9]+", str(label).lower()))
    return next((b for b, names in _BITS if parts & set(names)), None)


def narrowed(cand: dict | None, base: dict | None) -> list[str]:
    """Each entry where the candidate's numerics are narrower than the accepted engine's, as "<key> <old> -> <new>"."""
    cand, base = cand or {}, base or {}
    out = []
    for key in sorted(set(cand) | set(base)):
        old, new = base.get(key), cand.get(key)
        if old == new or new is None or old is None:  # nothing recorded on one side: nothing to compare
            continue
        bo, bn = bits(old), bits(new)
        if bo is None or bn is None or bn < bo:
            out.append(f"{key} {old} -> {new}")
    return out


def accuracy_compared(res: dict, ref: dict) -> bool:
    """Whether at least one task eval has an accuracy on both the candidate and the reference."""
    if (res.get("accuracy") or {}).get("acc") is not None and (ref.get("accuracy") or {}).get("acc") is not None:
        return True
    ref_evals = {e.get("eval") for e in ref.get("evals") or [] if e.get("acc") is not None}
    return any(e.get("acc") is not None and e.get("eval") in ref_evals for e in res.get("evals") or [])


def lossy_changes(res: dict, base: dict, lane: str | None) -> list[str]:
    """What makes this candidate lossy: narrowed numerics, or a request from the quant lane."""
    out = narrowed(res.get("numerics"), base.get("numerics"))
    if not out and lane == QUANT_LANE:
        out = ["numerics changed by the quant lane"]
    return out


def lossy_rule(changes: list[str], allowed: bool, compared: bool) -> tuple[bool, str]:
    """The rule for a lossy candidate: off, rejected; on, rejected with no benchmark compared, else its scores decide."""
    what = "; ".join(changes)
    if not allowed:
        return False, f"lossy numerics ({what}) and the owner has not allowed them (fidelity.lossy is off)"
    if not compared:
        return False, f"lossy numerics ({what}) with no task accuracy compared against the reference"
    return True, f"lossy numerics ({what}) allowed by the owner: the benchmark scores are the bar"


def over_kl_budget(kl: float | None, start_kl: float | None, budget: float | None) -> str | None:
    """Why a lossy candidate's KL is worth an alert, or None. The owner's optional budget is one total over the starting
    engine's KL."""
    if budget is None:
        return None
    if kl is None:
        return "no KL measured to compare with the owner's KL budget"
    limit = (start_kl or 0.0) + budget
    return None if kl <= limit else (f"KL k3 {kl:.3g} over the owner's KL budget {limit:.3g} (the starting engine's "
                                     f"{start_kl or 0.0:.3g} + {budget:g})")
