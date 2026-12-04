"""Inflection points: the decisions where the stack changed its kind of approach, read from a run's ledger.

A turning point is a change that reached the main deployment (the run's integration branch) and belongs to a different
approach than the one before it: one kernel, then several kernels fused, then a megakernel, a drafter rewrite, a new
GPU layout. Every point comes from a ledger record and names it, so each can be checked. Nothing here is stored, so the
picture can't drift from the record. The approach is the record's own `approach` when it has one; otherwise it is worked
out from the lever's words and lane, and marked `inferred`."""
from __future__ import annotations

import datetime as dt
import re

from arc import ledger

# approach -> (label, words that name it). Order matters: the first match wins, most specific first.
APPROACHES: dict[str, tuple[str, str]] = {
    "megakernel": ("Megakernel", r"mega-?kernel|whole[- ]step kernel|persistent kernel"),
    "layout": ("GPU layout", r"\btp\d|\bcp\d|adp|ep\d|context[- ]parallel|attention[- ]dp|layout|split (the )?prompt|borrowed prefill|"
                             r"hot[- ]expert|expert replication|\beplb\b|balance routed experts"),
    "fusion": ("Kernel fusion", r"\bfus(e|ed|ion|ing)\b|grouped gemm\+|fused"),
    "drafter": ("Drafter or verifier rewrite", r"drafter|draft head|draft model|dspark|dflash|specul|spec[- ]?dec|verif(y|ier)|acceptance"),
    "precision": ("Number format", r"quantiz|\bfp8\b|\bfp4\b|nvfp4|w4a16|mxfp4|precision|low[- ]bit"),
    "cache": ("Prompt and memory cache", r"prefix|replay|host tier|kv (tier|cache|compress)|reuse"),
    "scheduling": ("Scheduling", r"schedul|admission|decode turn|chunk|placement|interleav|overlap|batch(ing)?|waiting"),
    "runtime": ("Runtime rewrite", r"rust|runtime|host gap|zero-sync|step driver|cuda graph|graph capture"),
    "kernel": ("Single kernel", r"kernel|attention|gemm|moe|softmax|top-?k|norm|silu|embedding|rope"),
    "settings": ("Settings", r"setting|max_batch|config search|chunk size|gmu"),
}
LANE_APPROACH = {"kernels": "kernel", "step": "fusion", "sched": "scheduling", "runtime": "runtime",
                 "specdec": "drafter", "arith": "precision", "quant": "precision", "integration": None}
MAX_WHY = 240


def classify(*words: str | None, lane: str | None = None) -> tuple[str, bool]:
    """(approach, inferred) for a change: from the words that describe it, else from its lane."""
    text = " ".join(w for w in words if w).lower()
    for key, (_, rx) in APPROACHES.items():
        if re.search(rx, text):
            return key, True
    return LANE_APPROACH.get(lane or "", None) or "kernel", True


def _ts(t) -> float | None:
    if isinstance(t, (int, float)):
        return float(t)
    try:
        return dt.datetime.fromisoformat(str(t)).timestamp()
    except ValueError:
        return None


def _conc_points(points) -> list[dict]:
    return [{"conc": p.get("conc"), "tput_per_gpu": p.get("tput_per_gpu"), "p90_intvty": p.get("p90_intvty"),
             "p90_ttft": p.get("p90_ttft"), "mode": _kind(p)} for p in points or [] if isinstance(p, dict)]


def _kind(r: dict, fixed: dict | None = None) -> str | None:
    """Whether a measurement is "official" (3,600 s) or "fast" (1,200 s): a correction's word first (fixed), then how
    long it ran, then its own label; None when nothing says."""
    label, ran = str((fixed or {}).get("mode") or ""), r.get("duration_s")
    if not label and isinstance(ran, (int, float)):
        return "official" if ran >= 3000 else "fast"
    label = label or str(r.get("mode") or "")
    return next((k for k in ("official", "fast") if label.startswith(k)), None)


def _lever_facts(levers: list[dict]) -> dict[str, dict]:
    """Each lever's latest words: its lane, evidence for trying it and the gain it was expected to bring."""
    out: dict[str, dict] = {}
    for r in levers:
        name = r.get("lever")
        if not name:
            continue
        d = out.setdefault(name, {})
        if r.get("kind") == "lever_proposed":
            d.update(lane=r.get("lane"), phase=r.get("phase"), approach=r.get("approach"),
                     why=r.get("evidence"), est_gain_pct=r.get("est_gain_pct"), source=r.get("source"))
        elif r.get("status") == "staffed":
            d["staffed"] = r.get("evidence")
    return out


def inflections(rid: str) -> dict:
    """{"points": measurements of the main deployment over time, "events": decisions, newest last, "approaches": labels,
    "live": the release the last deploy put in front of users, when there is one}."""
    read = lambda s: [r.get("rec", r) for r in ledger.read(rid, s)]  # noqa: E731 (the ledger's records, bare)
    levers, loop = _lever_facts(read("levers")), read("loop")
    gates, releases, alerts = read("gate"), read("releases"), read("alerts")
    events: list[dict] = []
    measured: list[dict] = []
    fixes = {(r.get("tag"), r.get("conc")): r for r in read("points") if r.get("kind") == "agentx_point_correction" and r.get("mode")}
    for r in read("points"):
        if r.get("kind") == "agentx_point" and r.get("role") in (None, "ours") \
                and not str(r.get("engine") or "").lower().startswith(("vllm", "sglang")):
            measured.append({"t": _ts(r.get("t")), "conc": r.get("conc"), "tput_per_gpu": r.get("tput_per_gpu"),
                             "p90_intvty": r.get("p90_intvty"), "round": r.get("round"), "sample": bool(r.get("sample")),
                             "mode": _kind(r, fixes.get((r.get("tag"), r.get("conc"))))})
    for r in loop:
        t = _ts(r.get("t"))
        if r.get("kind") == "integration":
            merged, reverted = list(r.get("merged") or []), list(r.get("reverted") or [])
            for name in merged or reverted:
                f = levers.get(name, {})
                approach, inferred = (f["approach"], False) if f.get("approach") else classify(name, f.get("phase"), lane=f.get("lane"))
                events.append({"t": t, "kind": "merged" if merged else "rolled_back", "lever": name, "lane": f.get("lane"),
                               "approach": approach, "inferred": inferred, "round": r.get("round"), "commit": r.get("commit"),
                               "verdict": r.get("verdict"), "why": str(f.get("why") or f.get("staffed") or "")[:MAX_WHY],
                               "result": str(r.get("reason") or "")[:MAX_WHY],
                               "points": _conc_points((r.get("result") or {}).get("points"))})
        elif r.get("kind") == "layout_baseline":  # a GPU layout switch that passed the gate and was confirmed in force
            events.append({"t": t, "kind": "merged", "lever": r.get("lever"), "lane": "layout", "approach": "layout", "inferred": False,
                           "round": r.get("round"), "commit": r.get("commit"), "verdict": r.get("verdict"), "why": str(r.get("why") or "")[:MAX_WHY],
                           "result": str(r.get("reason") or "")[:MAX_WHY], "points": _conc_points((r.get("result") or {}).get("points"))})
        elif r.get("kind") == "config_baseline":
            events.append({"t": t, "kind": "merged", "lever": f"Settings: {r.get('settings')}", "lane": None,
                           "approach": "settings", "inferred": False, "round": r.get("round"), "commit": r.get("commit"),
                           "verdict": r.get("verdict"), "why": "config search", "result": str(r.get("reason") or "")[:MAX_WHY],
                           "points": _conc_points((r.get("result") or {}).get("points"))})
    for r in gates:
        if r.get("kind") != "gate_verdict" or r.get("lane") in (None, "integration"):
            continue
        if r.get("verdict") in ("rejected", "failed"):
            f = levers.get(r.get("lever") or "", {})
            approach, inferred = (f["approach"], False) if f.get("approach") else classify(r.get("lever"), f.get("phase"), lane=r.get("lane"))
            events.append({"t": _ts(r.get("t")), "kind": "rejected", "lever": r.get("lever"), "lane": r.get("lane"),
                           "approach": approach, "inferred": inferred, "round": None, "commit": r.get("commit"),
                           "verdict": r.get("verdict"), "why": str(f.get("why") or "")[:MAX_WHY],
                           "result": str(r.get("reason") or "")[:MAX_WHY], "points": []})
    for r in releases + alerts:
        if r.get("kind") in ("current", "rollback_done", "rollback"):
            events.append({"t": _ts(r.get("t")), "kind": "deployed" if r.get("kind") == "current" else "rolled_back",
                           "lever": f"Release {r.get('version') or r.get('release') or ''}".strip(), "lane": None,
                           "approach": "deploy", "inferred": False, "round": None, "commit": r.get("commit"),
                           "verdict": None, "why": "", "result": str(r.get("summary") or r.get("reason") or "")[:MAX_WHY],
                           "points": []})
    for e in events:
        e["title"] = APPROACHES.get(e["approach"], ("Release", ""))[0]
    choices = read("decide")
    for r in choices:
        if r.get("kind") == "layout_rolled_back":  # a layout switch that failed once it was in force
            events.append({"t": _ts(r.get("t")), "kind": "rolled_back", "lever": r.get("lever"), "lane": "layout", "approach": "layout",
                           "inferred": False, "round": None, "commit": None, "verdict": None, "why": "",
                           "result": str(r.get("reason") or "")[:MAX_WHY], "points": []})
    events = sorted((e for e in events if e["t"] is not None), key=lambda e: e["t"])
    # a turning point: a merge whose approach differs from the merge before it
    before = None
    for e in events:
        e["turning"] = False
        if e["kind"] != "merged" or e["approach"] == "settings":
            continue
        if before is not None and e["approach"] != before:
            e["turning"], e["from_approach"], e["from_title"] = True, before, APPROACHES[before][0]
        elif before is None:
            e["turning"], e["from_approach"], e["from_title"] = True, None, "Template engine"
        before = e["approach"]
    live = next((e for e in reversed(events) if e["kind"] == "deployed"), None)
    bars, by_kind = {}, {}
    for r in read("points"):
        if r.get("role") == "bar" or (r.get("kind") == "ref_point"):
            bars[r.get("conc")] = {"engine": r.get("engine"), "tput_per_gpu": r.get("tput_per_gpu"),
                                   "p90_intvty": r.get("p90_intvty"), "mode": _kind(r, fixes.get((r.get("tag"), r.get("conc"))))}
            by_kind.setdefault(r.get("conc"), {})[bars[r.get("conc")]["mode"] or ""] = bars[r.get("conc")]  # the newest of its kind
    small = lambda c: {k: c.get(k) for k in ("title", "type", "gain_pct", "band_pct", "odds", "cost_usd", "why", "reason")}  # noqa: E731
    decisions = [{"t": _ts(r.get("t")), "round": r.get("round"), "kind": r["kind"], "summary": r.get("summary"),
                  "hot_spots": r.get("hot_spots") or [], **{k: [small(c) for c in r.get(k) or []] for k in ("try", "skip", "watch")}}
                 for r in choices if r.get("kind") in ("round", "kernel_order")]
    layouts = [{"t": _ts(r.get("t")), "round": r.get("round"), "layout": r.get("layout"), "predicted": r.get("predicted"),
                "measured": r.get("measured"), "err_pct": r.get("err_pct"), "gate": r.get("gate"),
                "reason": r.get("reason") or r.get("refused")} for r in choices if r.get("kind") in ("loop_miss", "loop_failed")]
    return {"run": rid, "decisions": decisions, "layouts_tried": layouts, "bars": bars, "bars_by_kind": by_kind, "points": sorted((p for p in measured if p["t"]), key=lambda p: p["t"]), "events": events,
            "approaches": {k: v[0] for k, v in APPROACHES.items()},
            "live": {"release": live["lever"], "t": live["t"]} if live else None,
            "counts": {k: sum(e["kind"] == k for e in events) for k in ("merged", "rejected", "rolled_back", "deployed")}}
