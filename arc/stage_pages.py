"""The v2 and v3 stage pages' data (/app/runs/<id>/v2, /app/runs/<id>/v3): what the kernel loop (arc/kernel_loop.py,
stream `kloop`) and the overhead loop (arc/overhead_loop.py, stream `oloop`) recorded, in the order a reader asks:

  v2  the traffic-weighted ranking of sites (each site's time per step at each traffic shape, the shape's share of the
      benchmark, the floor, seconds lost per hour), the site map, then each round: the task chosen, each candidate kernel
      with its checks (planted faults, recorded calls, the negative control), its measured speed against the engine's own
      kernel, the gate verdicts, integration and the re-measured step; and how each gap ended.
  v3  the overhead sites ranked the same way, the drill-downs (what was predicted, what was measured), the lever gates,
      the re-measured step. With no overhead-loop record yet, the sites are worked out here from the newest profile
      records of the model by the loop's own functions (overhead_loop.sites and rank), and the page says so.

Every number carries its source: the ledger file and line it was read from, or the file it was worked out from. The
run's own records first; with none, the newest run of the same model on the same GPUs (stages_app's model join).
"""
from __future__ import annotations

import json
from pathlib import Path

from arc import stages_app

# the kernel loop's record kinds, in the order a round makes them (arc/kernel_loop.py)
ROUND_KINDS = ("round_start", "task", "reference", "reference_refused", "seed", "made", "optest", "wired", "kernel_names",
               "post", "task_done", "rollback_started", "round_done")
GAP_KINDS = ("gap_closed", "gap_stopped", "gap_reopened", "floor_beaten")


def _lines(rd: Path, stream: str) -> list[tuple[int, dict]]:
    f = rd / "ledger" / f"{stream}.jsonl"
    if not f.exists():
        return []
    out = []
    for i, ln in enumerate(f.read_text().splitlines()):
        try:
            r = json.loads(ln)
        except ValueError:
            continue
        out.append((i + 1, r.get("rec", r)))
    return out


def _src(rid: str, stream: str, line: int, kind: str | None) -> dict:
    return {"file": f"runs/{rid}/ledger/{stream}.jsonl", "line": line, "kind": kind}


def _with_kloop(run: str) -> tuple[str, Path] | None:
    """The run whose kernel loop to show: this run when it has one, else the newest run of the model that has."""
    best = None
    for rid, rd in stages_app._same_machine_runs(run):
        f = rd / "ledger" / "kloop.jsonl"
        if f.exists() and f.stat().st_size:
            if rid == run:
                return rid, rd
            if best is None or f.stat().st_mtime > best[2]:
                best = (rid, rd, f.stat().st_mtime)
    return (best[0], best[1]) if best else None


def v2(run: str) -> dict:
    """The kernel loop of this run (or the model's newest one), as the v2 page reads it."""
    found = _with_kloop(run)
    if not found:
        return {"run": run, "from": None, "profiles": [], "rounds": [], "gaps": [], "site_map": None, "probe": None,
                "gates": [], "integration": [], "pending": [p for p in stages_app.pending(run) if p["stage"] == "v2"]}
    rid, rd = found
    k = _lines(rd, "kloop")
    probe = next(((i, r) for i, r in reversed(k) if r.get("kind") == "probe"), None)
    profiles = []
    for i, r in k:
        if r.get("kind") != "profile":
            continue
        regs = r.get("regimes") or {}
        sites = []
        for s in sorted(r.get("sites") or [], key=lambda s: -(s.get("lost_s_per_h") or 0)):
            sites.append({"site": s.get("site"), "family": s.get("family"), "bound": s.get("bound"), "us": s.get("us"),
                          "floor_us": s.get("floor_us"), "ratio": s.get("ratio"), "lost_s_per_h": s.get("lost_s_per_h"),
                          "top_regime": s.get("top_regime"),
                          "regimes": {g: {"us": v.get("us"), "calls": v.get("calls"), "weight": v.get("weight")}
                                      for g, v in (s.get("regimes") or {}).items()},
                          "floor_basis": {g: v.get("basis") for g, v in (s.get("v1") or {}).items()} or None})
        profiles.append({"id": r.get("id"), "commit": r.get("commit"), "t": stages_app._t(r.get("t")), "how": r.get("how"),
                         "lost_s_per_h": r.get("lost_s_per_h"), "floor_probed": r.get("floor_probed"),
                         "regimes": {g: {"wall_us": v.get("wall_us"), "host_gap_us": v.get("host_gap_us"), "weight": v.get("weight")}
                                     for g, v in regs.items()},
                         "sites": sites, "source": _src(rid, "kloop", i, "profile")})
    site_map = next(({**{x: r.get(x) for x in ("ok", "why", "author", "sites", "commit")}, "t": stages_app._t(r.get("t")),
                      "source": _src(rid, "kloop", i, "site_map")} for i, r in reversed(k) if r.get("kind") == "site_map"), None)
    # rounds: every record of a round, grouped by task (a task's candidate, checks, verdicts, measured gain)
    tasks: dict = {}
    rounds: dict = {}
    for i, r in k:
        kind = r.get("kind")
        if kind == "round_start":
            rounds.setdefault(r.get("round"), {"round": r.get("round"), "profile": r.get("profile"), "picks": r.get("picks"),
                                               "t": stages_app._t(r.get("t")), "source": _src(rid, "kloop", i, kind), "tasks": []})
        elif kind == "round_done":
            rounds.setdefault(r.get("round"), {"round": r.get("round"), "tasks": []}).update(
                {"done": {"lost_s_per_h": r.get("lost_s_per_h"), "t": stages_app._t(r.get("t")), "source": _src(rid, "kloop", i, kind)}})
        elif kind in ROUND_KINDS and r.get("task"):
            t = tasks.setdefault(r["task"], {"task": r["task"], "site": r.get("site"), "round": r.get("round"), "steps": []})
            t["site"] = t["site"] or r.get("site")
            t["steps"].append({"kind": kind, "t": stages_app._t(r.get("t")), "summary": r.get("summary"),
                               **{x: r.get(x) for x in ("verdict", "gain_pct", "passed", "why", "speedup", "sha256", "approach",
                                                         "attempt_no", "base_commit", "commit", "branch", "names", "reason", "request")
                                  if r.get(x) is not None},
                               "source": _src(rid, "kloop", i, kind)})
    # the gate and kar verdicts that name a task (streams gate, kar, negctl), and the loop's integration records
    gates = []
    for stream in ("gate", "kar", "negctl"):
        for i, r in _lines(rd, stream):
            ag = r.get("agent")
            if ag in tasks and str(r.get("kind", "")).endswith("verdict"):
                g = {"stream": stream, "kind": r.get("kind"), "task": ag, "t": stages_app._t(r.get("t")),
                     **{x: r.get(x) for x in ("status", "verdict", "passed", "reason", "why", "lever", "checks", "speedup") if r.get(x) is not None},
                     "source": _src(rid, stream, i, r.get("kind"))}
                gates.append(g)
                tasks[ag].setdefault("verdicts", []).append(g)
    integration = [{"t": stages_app._t(r.get("t")), **{x: r.get(x) for x in ("round", "branch", "merged", "commit", "verdict", "numbers")
                                                         if r.get(x) is not None},
                    "source": _src(rid, "loop", i, r.get("kind"))}
                   for i, r in _lines(rd, "loop") if r.get("kind") == "integration"]
    for t in tasks.values():
        rounds.setdefault(t["round"], {"round": t["round"], "tasks": []})["tasks"].append(t)
    gaps: dict = {}
    for i, r in k:
        if r.get("kind") in GAP_KINDS and r.get("site"):
            gaps[r["site"]] = {"site": r["site"], "kind": r["kind"], "how": r.get("how"), "why": r.get("why"),
                               "measured_us": r.get("measured_us"), "floor_us": r.get("floor_us"), "lost_s_per_h": r.get("lost_s_per_h"),
                               "attempts": len(r.get("attempts") or []), "t": stages_app._t(r.get("t")), "source": _src(rid, "kloop", i, r["kind"])}
    return {"run": run, "from": None if rid == run else {"run": rid},
            "probe": {**probe[1].get("probe", {}), "rates": (probe[1].get("probe") or {}).get("source"), "t": stages_app._t(probe[1].get("t")),
                      "source": _src(rid, "kloop", probe[0], "probe")} if probe else None,
            "profiles": profiles, "site_map": site_map, "rounds": [rounds[x] for x in sorted(rounds, key=lambda x: (x is None, x))],
            "gaps": sorted(gaps.values(), key=lambda g: -(g.get("lost_s_per_h") or 0)), "gates": gates, "integration": integration,
            "pending": [p for p in stages_app.pending(run) if p["stage"] == "v2"]}


def v3(run: str) -> dict:
    """The overhead loop of this run (or the model's newest), else the overhead sites worked out from the newest
    profile records of the model by the loop's own functions."""
    from arc import overhead_loop as OL
    with_oloop = None
    for rid, rd in stages_app._same_machine_runs(run):
        f = rd / "ledger" / "oloop.jsonl"
        if f.exists() and f.stat().st_size and (with_oloop is None or rid == run or f.stat().st_mtime > with_oloop[2]):
            with_oloop = (rid, rd, f.stat().st_mtime)
            if rid == run:
                break
    if with_oloop:
        rid, rd, _ = with_oloop
        recs = _lines(rd, "oloop")
        last_sites = next(((i, r) for i, r in reversed(recs) if r.get("kind") == "sites"), None)
        steps = [{"kind": r.get("kind"), "t": stages_app._t(r.get("t")), "summary": r.get("summary"),
                  **{x: r.get(x) for x in ("lever", "site", "scenario", "verdict", "predicted", "results", "lost_ms", "commit", "flag", "tag", "error")
                     if r.get(x) is not None},
                  "source": _src(rid, "oloop", i, r.get("kind"))}
                 for i, r in recs if r.get("kind") != "sites"]
        return {"run": run, "from": None if rid == run else {"run": rid}, "computed_here": False,
                "sites": (last_sites[1].get("sites") or []) if last_sites else [],
                "sites_source": _src(rid, "oloop", last_sites[0], "sites") if last_sites else None,
                "weighted_by": last_sites[1].get("weighted_by") if last_sites else None, "steps": steps,
                "pending": [p for p in stages_app.pending(run) if p["stage"] == "v3"]}
    # no overhead-loop record: the newest profile records of the model, ranked by the loop's own functions
    best = None
    for rid, rd in stages_app._same_machine_runs(run):
        prof = rd / "profile"
        if prof.exists():
            files = [p for p in prof.glob("*/*.json") if p.name not in OL.NOT_RECORDS]
            if files:
                t = max(p.stat().st_mtime for p in files)
                if best is None or rid == run or t > best[2]:
                    best = (rid, rd, t)
                    if rid == run:
                        break
    if not best:
        return {"run": run, "from": None, "computed_here": False, "sites": [], "steps": [],
                "pending": [p for p in stages_app.pending(run) if p["stage"] == "v3"]}
    rid, rd, t = best
    # the fixed benchmark's traffic of this model (stream accounting, kind traffic_shares: the newest), as the loop weights it
    shares, basis = None, None
    for orid, ord_ in stages_app._same_machine_runs(run):
        for i, r in _lines(ord_, "accounting"):
            if r.get("kind") == "traffic_shares" and isinstance(r.get("shares"), dict):
                tt = stages_app._t(r.get("t")) or 0
                if shares is None or tt > shares[0]:
                    shares = (tt, r["shares"], orid, i, r.get("load"), r.get("setting"))
    try:
        found = OL.sites(OL.records_of(rd))
        weights = None
        if shares:
            weights = {sid: v["share"] for sid, v in OL.scenario_weights(found, shares[1]).items()}
            basis = (f"the fixed benchmark's traffic at {shares[4]} users (runs/{shares[2]}/ledger/accounting.jsonl line {shares[3]}, "
                     f"traffic_shares{', setting ' + shares[5] if shares[5] else ''})")
        ranked = OL.rank(found, weights, basis)
    except (OSError, ValueError, KeyError, TypeError) as e:
        return {"run": run, "from": {"run": rid}, "computed_here": True, "sites": [], "steps": [], "error": f"{type(e).__name__}: {e}"[:300],
                "pending": [p for p in stages_app.pending(run) if p["stage"] == "v3"]}
    keep = ("scenario", "regime", "batch", "prompt_tokens", "kind", "lost_ms", "step_ms", "mean_step_ms", "busy_ms", "gap_ms",
            "seconds_lost_per_hour", "share_of_traffic", "lost_fraction_of_step", "weighted_by", "tag", "window", "levers", "evidence")
    sites = [{x: s.get(x) for x in keep if x in s} for s in ranked[:20]]
    for s in sites:
        s["source"] = {"file": f"runs/{rid}/profile/{s.get('tag')}/{s.get('scenario')}.json", "how": "arc/overhead_loop.py sites() and rank()"}
    return {"run": run, "from": None if rid == run else {"run": rid}, "computed_here": True, "t": t, "sites": sites, "steps": [],
            "weighted_by": sites[0].get("weighted_by") if sites else None,
            "pending": [p for p in stages_app.pending(run) if p["stage"] == "v3"]}
