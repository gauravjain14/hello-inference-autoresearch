"""The re-run proposal (docs/live_loop.md, sections 4 to 6): a child run of the deployed run, on a trace of the new
traffic, recorded as a steering proposal of type `rerun` (arc/steering.py's proposals stream).

The child is an ordinary run: the parent's spec with the new trace as its workload, the parent's deployment, and
`origin` naming the parent (and its engine commit), the live run, the proposal, the profile and the alert. The
engine phase is meant to start from `origin.parent_commit`, so that round 0 is the deployed engine and the speed gate
compares every candidate with it on the new traffic; the orchestrator does not read `origin` yet
(docs/live_loop.md, section 9). The planner checks the child's plan before it is proposed; a plan the planner can't
make is shown as such, not hidden. Approving the proposal launches `launch_spec(content)`: the trace travels inside
the spec, so the launcher stores it with the child (runs/<child>/inputs/trace.jsonl) as it does an upload.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from arc.ledger import ROOT
from arc.live.profile import public, spec_workload
from arc.spec import Live, Origin, RunSpec

# What a replay on synthetic content gets only approximately right (docs/live_loop.md, section 8), by the point
# metric names the run reports (arc/agentx_metrics.py).
APPROX_DRAFTER = ("p90_intvty", "tput_per_gpu")  # speculative-decoding acceptance depends on the tokens
APPROX_MOE = ("p90_intvty", "p90_ttft", "tput_per_gpu")  # expert routing (and so every step time) depends on the tokens
APPROX_ALWAYS = ("prefix_hit",)  # hash-block granularity, and no context from before the window


def approximate(content_captured: bool, drafter: bool, moe: bool) -> list[dict]:
    """The reported numbers a replay of this trace gets only approximately, each with its reason."""
    why: dict[str, list[str]] = {}
    for m in APPROX_ALWAYS:
        why.setdefault(m, []).append("prefix reuse is replayed at 512-token block granularity, and sessions already "
                                     "running when the window began are replayed without their earlier context")
    if content_captured:  # the real tokens replay: only the window's edge remains
        return [{"metric": m, "why": "; ".join(w)} for m, w in why.items()]
    if drafter:
        for m in APPROX_DRAFTER:
            why.setdefault(m, []).append("speculative-decoding acceptance depends on prompt content")
    if moe:
        for m in APPROX_MOE:
            why.setdefault(m, []).append("expert routing depends on prompt content")
    return [{"metric": m, "why": "; ".join(w)} for m, w in why.items()]


def write_trace(directory: Path, name: str, rows: list[dict]) -> tuple[Path, str]:
    """Write a trace as JSONL under a new name (an existing file is never overwritten). Returns (path, sha256)."""
    directory.mkdir(parents=True, exist_ok=True)
    text = "".join(json.dumps(r) + "\n" for r in rows)
    path, n = directory / f"{name}.jsonl", 1
    while path.exists():
        n += 1
        path = directory / f"{name}-{n}.jsonl"
    path.write_text(text)
    return path, hashlib.sha256(text.encode()).hexdigest()


def child_spec(parent: RunSpec, profile: dict, trace_file: str, *, parent_run: str, live_run: str | None,
               proposal: str, alert: str | None = None, parent_commit: str | None = None,
               budget_usd: float | None = None, conc: list[int] | None = None) -> RunSpec:
    """The re-run's spec: the parent's, on the new trace, starting from the parent's deployment."""
    d = parent.model_dump()
    wl = spec_workload(profile, trace_file, mode=parent.workload.mode, conc=conc)
    d["workload"] = {**wl.model_dump(), "duration_s": parent.workload.duration_s}
    d["budget_usd"] = budget_usd or parent.budget_usd
    d["live"] = Live().model_dump()  # a re-run optimizes; the live run that asked for it keeps watching
    d["origin"] = Origin(parent=parent_run, parent_commit=parent_commit, live_run=live_run, proposal=proposal,
                         profile=profile.get("id"), alert=alert).model_dump()
    d["note"] = f"re-run of {parent_run} on live traffic ({profile.get('id') or profile['trace_sha256'][:12]})"
    return RunSpec.model_validate(d)


def check_plan(spec: RunSpec) -> dict:
    """The planner's plan for the child, compact: accepted when it found at least one layout for the new trace."""
    from arc.planner import api as plan_api
    try:
        dep = spec.deployment  # the GPU count the orchestrator plans for (compute_plan)
        req = plan_api.PlanRequest(model=spec.model, revision=spec.revision,
                                   hardware={"gpu": spec.hardware.gpu,
                                             "count": dep.gpus if dep and dep.gpus else spec.hardware.count},
                                   workload=spec.workload.model_dump(exclude={"trace_jsonl"}),
                                   slo=spec.slo.model_dump())
        plan = plan_api.plan(req)
    except Exception as e:  # noqa: BLE001 - a plan that can't be made is shown, never hidden
        return {"accepted": False, "error": f"{type(e).__name__}: {e}"[:400]}
    picks = plan.get("picks") or {}
    pick = picks.get("slo") or picks.get("throughput")
    c = next((x for x in plan["candidates"] if x["id"] == pick), None)
    m = plan.get("model") or {}
    wl = plan.get("workload") or {}
    from_trace = str(wl.get("label") or "").startswith("trace")  # not AgentX's shapes in its place
    return {"accepted": bool(plan["candidates"]) and from_trace, "from_trace": from_trace,
            "candidates": len(plan["candidates"]), "chosen": pick, "label": c and c["label"],
            "at_slo": c and c.get("at_slo"), "workload": wl, "notes": plan.get("notes"),
            "assumptions": plan.get("assumptions"), "drafter": bool(m.get("drafter")), "moe": bool(m.get("moe"))}


def rerun_item(n: int, *, parent_run: str, parent: RunSpec, profile: dict, reference: dict, alert: dict | None,
               trace_file: str, live_run: str | None, parent_commit: str | None = None,
               budget_usd: float | None = None, budget_source: str | None = None) -> dict:
    """The proposal `rerun-<n>`, in the shape Steering.propose records ({id, type, round, content, options,
    rationale}). budget_usd: the live run's `live.rerun_budget_usd` (budget_source "live_setting") or an owner's
    edit ("set"); None: the parent run's budget ("parent_default")."""
    pid = f"rerun-{n}"
    spec = child_spec(parent, profile, trace_file, parent_run=parent_run, live_run=live_run, proposal=pid,
                      alert=alert and alert.get("alert_id"), parent_commit=parent_commit, budget_usd=budget_usd)
    plan = check_plan(spec)
    source = (budget_source or "set") if budget_usd else "parent_default"
    shape, ref = profile["shape"], reference.get("shape") or {}
    rationale = (f"the traffic changed ({(alert or {}).get('summary') or 'drift'}); re-run the loop on "
                 f"{profile['requests']:,} requests of the new traffic: prompts {ref.get('isl') or 0:,.0f} -> "
                 f"{shape['isl']:,.0f} tokens, outputs {ref.get('osl') or 0:,.0f} -> {shape['osl']:,.0f}, budget "
                 f"${spec.budget_usd:g} ({source.replace('_', ' ')})"
                 + ("" if plan["accepted"] else f"; the planner could not plan it: {plan.get('error') or 'no layout'}"))
    content = {"alert": alert and alert.get("alert_id"), "profile": public(profile),
               "reference_profile": reference.get("id"), "spec": spec.model_dump(), "budget_usd": spec.budget_usd,
               "budget_source": source, "timeline_h": spec.timeline_h, "plan": plan, "window": profile.get("window"),
               "requests": profile["requests"], "trace_file": trace_file,
               "approximate": approximate(profile.get("content_captured", False), plan.get("drafter", False),
                                          plan.get("moe", False)),
               "child_run": None}
    return {"id": pid, "type": "rerun", "round": None, "content": content, "options": {"edit": "rerun"},
            "rationale": rationale[:600]}


def launch_spec(content: dict) -> RunSpec:
    """The spec to launch when a re-run proposal is approved: the proposal's spec with its trace inline (checked
    against the sha256 recorded when it was proposed), so runs.create stores it with the child run and the replay
    reads it from there (infra/launcher/job.py reads runs/<rid>/inputs/trace.jsonl, never another path)."""
    text = (ROOT / content["trace_file"]).read_text()  # relative to ARC_HOME, as the launcher stores traces
    want = content.get("trace_sha256")
    if want and hashlib.sha256(text.encode()).hexdigest() != want:
        raise ValueError(f"the trace {content['trace_file']} changed since it was proposed")
    d = json.loads(json.dumps(content["spec"]))
    d["workload"].update(trace_jsonl=text, trace_file=None,
                         trace_name=d["workload"].get("trace_name") or Path(content["trace_file"]).name)
    return RunSpec.model_validate(d)
