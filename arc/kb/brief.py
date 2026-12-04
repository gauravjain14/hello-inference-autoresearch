"""The knowledge base as an agent's brief shows it: the findings that apply to one run, for one lane, in sections.

A finding applies when its scope fits the run (family, hardware, engine, workload, and the model's features: see
Finding.matches). The sections:
  family     findings about this model family
  hardware   the GPU's measured numbers (bring-up probe findings), one line
  failure    failure modes seen before on any model, with their fixes
  pattern    performance patterns measured before, with their numbers and the condition they hold in
  benchmark  benchmark and measurement method facts
  other      anything else in scope, so nothing that applies is dropped silently
Within a section, findings on the lane's own topics come first, then the more specific, then the newer; each
section has a cap. A finding from another model is shown only when nothing in its scope excludes this one; its
claim says where it was measured.
"""
from __future__ import annotations

from arc.kb.priors import relevant
from arc.kb.store import Finding

CATEGORIES = {
    "failure": "Failure modes seen before (any model), and their fixes",
    "pattern": "Performance patterns measured before; where another model was measured, check the condition first",
    "benchmark": "Benchmark and measurement facts",
}
CAPS = {"family": 10, "failure": 12, "pattern": 10, "benchmark": 10, "other": 4}
# The topics each lane's work touches first. Every lane gets every section; these only order them.
LANE_TOPICS = {
    "port": ("bring-up", "correctness", "startup", "fidelity", "graphs", "profiling", "quality"),
    "kernels": ("kernels", "gemm", "attention", "moe", "profiling", "precision", "hardware"),
    "ksites": ("kernels", "gemm", "attention", "moe", "profiling", "hardware"),
    "ktask": ("kernels", "gemm", "attention", "moe", "profiling", "precision", "hardware"),
    "step": ("decode", "graphs", "launch", "collectives", "fusion", "profiling"),
    "runtime": ("host", "scheduling", "graphs", "launch", "profiling"),
    "sched": ("scheduling", "prefill", "caching", "agentic", "benchmark"),
    "specdec": ("spec-decode", "quality"),
    "arith": ("precision", "fidelity", "quality"),
    "quant": ("precision", "fidelity", "quality"),
    "integrate": ("correctness", "graphs", "fidelity"),
    "winner": (),
    "review": ("correctness", "fidelity", "graphs"),
    # the lever-invention step (docs/lever_invention.md): it reads everything; benchmark facts and spec-decode first
    "invent": ("benchmark", "scheduling", "caching", "spec-decode", "kernels", "correction"),
    "invent_grade": (),  # the replay's grader reads only the truth, the answer and the quote check: no KB section
    "invent_falsify": ("benchmark", "correction"),  # the falsify-first check of one invented lever (arc/invent.py)
}
# The winner brief carries every general finding that applies (DeepSeek-V4.1 on 4 GPUs: 32 patterns on 2026-12-03,
# with the public deepseek-ultrafast levers).
WINNER_CAPS = {"family": 16, "failure": 20, "pattern": 40, "benchmark": 20, "other": 8}


def _refs(f: Finding, n: int = 2) -> str:
    out = []
    for e in f.evidence[:n]:
        k = e.get("kind")
        if k == "ledger":
            out.append(f"{e.get('run')}/{e.get('stream')}" + (f"#{e['index']}" if "index" in e else ""))
        elif k in ("doc", "code", "artifact"):
            out.append(e.get("path", "") + (f"@{str(e['commit'])[:10]}" if e.get("commit") else ""))
        elif k == "commit":
            out.append(f"commit {str(e.get('commit'))[:10]}")
        else:
            out.append(e.get("url", ""))
    return ", ".join(out)


def line(f: Finding) -> str:
    """One finding as a brief shows it: the claim, when it holds, and where it comes from."""
    cond = f" Holds {f.condition['text'].rstrip('.')}." if f.condition else ""
    return f"- {f.claim.rstrip()}{cond} [{f.id}; {f.confidence}, {f.date}; evidence: {_refs(f)}]"


def _hardware_line(fs: list[Finding], gpus: int | None) -> tuple[str | None, list[str]]:
    """The measured numbers of the run's GPU type (the newest probe per quantity; collectives only at this GPU count),
    and the ids shown."""
    rows, ids = [], []
    for f in fs:
        hw = (f.structured or {}).get("hw") or {}
        if not hw.get("quantity") or (gpus and hw.get("count", 1) not in (1, gpus)):
            continue
        v = hw.get("value")
        rows.append(f"{hw['quantity']} " + (f"{v:g} {hw.get('unit', '')}".rstrip() if v is not None else "not supported")
                    + (f" (x{hw['count']})" if hw.get("count", 1) > 1 else ""))
        ids.append(f.id)
    if not rows:
        return None, []
    runs = sorted({f.measured_by.split(",")[0].removeprefix("run ") for f in fs if f.id in ids})
    return (f"- {fs[0].scope.get('hardware')}, measured by the bring-up probe: " + "; ".join(rows)
            + f". [hw/*; {', '.join(runs)}]"), ids


def blind_filter(blind: dict):
    """A blind test's KB filter (arc/kernel_spec.py KernelLoop.blind): True for a finding the authors must not see."""
    import re
    rx = [re.compile(x, re.I) for x in blind.get("deny") or []]
    ids = [x.lower() for x in blind.get("kb_exclude") or []]
    return lambda f: any(x in f.id.lower() for x in ids) or any(r.search(f.claim or "") for r in rx)


def sections(lane: str, gpus: int | None = None, exclude=None, **scope) -> dict[str, list[Finding]]:
    """The findings for a lane's brief, by section. An unknown lane is an error: it would silently get no ordering.
    `exclude(finding)` true: left out (a blind test's filter)."""
    if lane not in LANE_TOPICS:
        raise ValueError(f"lane {lane!r} has no entry in arc/kb/brief.py LANE_TOPICS")
    want = set(LANE_TOPICS[lane])
    fs = [f for f in relevant(limit=10_000, **scope) if f.kind != "capability"  # capabilities have their own section
          and not (exclude and exclude(f))]
    out: dict[str, list[Finding]] = {k: [] for k in ("family", "hardware", *CATEGORIES, "other")}
    for f in fs:  # relevant() gives the most specific first, then the newest
        if (f.structured or {}).get("hw"):
            out["hardware"].append(f)
        elif f.scope.get("family") not in (None, "*"):
            out["family"].append(f)
        else:
            cat = next((c for c in CATEGORIES if c in f.topics), "other")
            out[cat].append(f)
    caps = WINNER_CAPS if lane == "winner" else CAPS
    for k, rows in out.items():
        if k == "hardware":
            continue
        rows.sort(key=lambda f: not (want & set(f.topics)))  # stable: lane topics first, relevant()'s order kept
        out[k] = rows[:caps[k]]
    return out


def text(lane: str, gpus: int | None = None, exclude=None, **scope) -> tuple[str, list[str]]:
    """The brief's knowledge-base section and the ids of the findings it shows (`exclude`: a blind test's filter)."""
    s = sections(lane, gpus=gpus, exclude=exclude, **scope)
    parts, ids = [], []
    if s["family"]:
        parts.append("This model family:\n" + "\n".join(line(f) for f in s["family"]))
        ids += [f.id for f in s["family"]]
    hw, hw_ids = _hardware_line(s["hardware"], gpus)
    if hw:
        parts.append("This hardware:\n" + hw)
        ids += hw_ids
    for k, title in CATEGORIES.items():
        if s[k]:
            parts.append(f"{title}:\n" + "\n".join(line(f) for f in s[k]))
            ids += [f.id for f in s[k]]
    if s["other"]:
        parts.append("Other findings in this scope:\n" + "\n".join(line(f) for f in s["other"]))
        ids += [f.id for f in s["other"]]
    if not parts:
        return "(nothing recorded yet for this model family and hardware)", []
    return ("\n\n".join(parts) + "\n\nEvery finding is in arc/kb/seed.jsonl or the run's KB store by its id; a path@commit "
            "is that file in that commit (`git show <commit>:<path>`)."), ids
