"""Dry-run stand-in for the profile job (infra/launcher/job.py job_profile) as stage v3 asks for it: a drill-down of one
scenario at several shapes with the host sampled, or a site gate (the scenario with a flag off and on in one engine).
Same record shape as the real job's (runs/<rid>/profile/<tag>/<id>.json), every record marked "mock": SAMPLE data.

The planted truth, so the loop has something to find: the host work before the next launch of the scenario's newest
record grows with the tokens the batch holds (ARC_OLOOP_TRUTH=tokens; or "users", or "fixed"), and with the copy calls
recorded it is all before the launch. Each overhead change in the measured source tree (a mock lane's
arc_levers/<slug>.json whose lever is a v3 lever, arc/mock_agent.py) cuts that work by its gap_cut, on by default; a
variant that sets a lever's flag to 0 leaves that change out.
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path

from arc import overhead_levers as OL
from arc import overhead_loop as O


def _host_ms(gap: float, b0: int, t0: int, b: int, t: int) -> float:
    truth = os.environ.get("ARC_OLOOP_TRUTH", "tokens")
    if truth == "fixed":
        return gap
    return gap * (b / b0 if truth == "users" else (b * t) / (b0 * t0))


def _cut(src: str | None, off: set[str]) -> float:
    """The combined gap_cut of the measured tree's overhead changes (mock lane changes whose lever is a v3 lever), each
    on by default; a lever whose flag is set to 0 (in `off`, its lever id) is left out."""
    keep = 1.0
    for p in sorted((Path(src) / "arc_levers").glob("*.json")) if src else []:
        try:
            ch = json.loads(p.read_text())
        except (OSError, ValueError):
            continue
        lv = next((k for k in OL.LEVERS if str(ch.get("lever", "")).startswith(OL.text(k))), None)
        if lv and lv not in off:
            keep *= 1 - float(ch.get("gap_cut") or 0.0)
    return 1 - keep


def _off(env: dict) -> set[str]:
    return {m.group(1) for flag, val in (env or {}).items() if str(val) == "0" and (m := re.match(r"ARC_V3_(L\d)_", flag))}


def _record(sc: dict, ran: int, busy: float, host: float, step_extra: float = 0.0) -> dict:
    queued, under = 0.02 * host, 0.3
    gap = host + queued + under
    r0 = {"rank": 0, "kernels": 1500, "kernels_per_step": 1500.0, "busy_ms": round(busy, 3), "gap_ms": round(gap, 3),
          "span_ms": round(busy + gap, 3), "largest_gaps_ms": [round(host, 3)],
          "idle_split": {"min_gap_ms": 0.5, "before_launch_ms_per_step": round(host, 3),
                         "launched_not_started_ms_per_step": round(queued, 3), "not_matched_ms_per_step": 0.0,
                         "before_launch_ended_by": [["Memcpy HtoD (Pinned -> Device)", round(host, 3)]]},
          "host_during_idle": {"samples_in_idle": 400, "stacks": [
              {"frames": ["resin/scheduler.py:schedule", "resin/engine.py:step"], "share_of_idle_samples": 0.85}]},
          "host_calls_per_step": {"cudaGraphLaunch": [1.0, 2.0], "cudaEventSynchronize": [1.0, busy - 2],
                                  "cudaStreamSynchronize": [1.0, 0.01]}}
    step = busy + gap + step_extra
    return {"scenario": sc, "batch_on_this_replica": {"asked": sc["batch"], "ran": ran, "why": None}, "mock": True,
            "windows": [{"k": 0, "what": sc.get("kind"), "steps": 20, "step_ms": [round(step, 3)] * 20,
                         "recorded": {"ranks": [r0]}}]}


def profile(orch, p: dict) -> dict:
    """The mock profile job: records for p["only"]'s scenario at each of p["shapes"], and again per variant."""
    tag = p.get("tag") or "mock"
    have = {r["scenario"]["id"]: r for r in O.records_of(*orch.oloop.profile_dirs())}
    out_dir = orch.dir / "profile" / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for sid in p.get("only") or []:
        base = have.get(sid)
        if base is None:
            return {"error": f"mock profile: no record of {sid} to start from", "tag": tag, "mock": True}
        s0 = next((s for s in O.sites([base])), None)
        if s0 is None:
            return {"error": f"mock profile: {sid}'s record has no timed window", "tag": tag, "mock": True}
        b0, t0 = O.ran_batch(base), int(base["scenario"].get("prompt_tokens") or 1)
        shapes = (p.get("shapes") or {}).get(sid) or [{"batch": b0, "prompt_tokens": t0}]
        for sh in shapes:
            b, t = int(sh.get("batch", b0)), int(sh.get("prompt_tokens", t0))
            sc = {**base["scenario"], "id": f"{sid}@b{b}" + (f"p{t}" if t != base["scenario"].get("prompt_tokens") else ""),
                  "batch": b, "prompt_tokens": t}
            host = _host_ms(s0["gap_ms"], b0, t0, b, t)
            busy = s0["busy_ms"]  # the GPU's own work is not what this mock is about: kept as measured
            recs = [_record(sc, b, busy, host * (1 - _cut(p.get("resin_src"), set())))]
            for v in p.get("variants") or []:
                cut = _cut(p.get("resin_src"), _off(v.get("env") or {}))
                recs.append(_record({**sc, "id": f"{sc['id']}@{v['suffix']}", "variant": v["suffix"],
                                     "env": dict(v.get("env") or {})}, b, busy, host * (1 - cut)))
            for r in recs:
                (out_dir / f"{r['scenario']['id']}.json").write_text(json.dumps(r, indent=1))
                written.append(r["scenario"]["id"])
    return {"tag": tag, "job": p.get("job"), "scenarios": written, "records": sorted(f"{w}.json" for w in written),
            "prompts": "mock", "error": None, "sim_minutes": 20, "mock": True}
