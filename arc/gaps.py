"""Blocking gaps close themselves (the lead, 2026-12-03): when a record that satisfies an open blocking gap appears in any
home, the app records the run's new basis (`builds_on`) and `blocking_gap_closed`, as the app's own act (who: the app,
automatic), never as an intervention. Nothing a person does is needed.

One gap is known so far, "v0-baseline" (a stage run with no v0 result: arc/runs.py basis()). What satisfies it, as code
(`satisfies`): a fixed-benchmark load of OUR engine (`benchmark` stream, kind load_done, benchmark "fixed") by a run of
the same model on the same GPUs (type and count, from that run's spec), with the run's named setting (equal names; a
setting whose gate failed never counts), no forced acceptance length, and a point at one of the run's loads that is
valid, part of the fixed benchmark, and measured a throughput. The newest such record closes the gap; it is cited by
run and `benchmark:<sha prefix>`, as a person would have named it.

Called from the orchestrator at every phase it starts (`Orchestrator.run`) and from the 30-min audit loop on main's
code (`python -m arc.audit --close-gaps`, which reads every home), so a gap closes within one phase or one audit after
its record lands. An audit without --close-gaps (by hand, or a suite's audit of a commit) writes to no run.

    python -m arc.gaps [--dry]          # close what can be closed in every home; --dry: say what would close
"""
from __future__ import annotations

import argparse
import contextlib
import json
from pathlib import Path

from arc import ledger

WHO = "the app (automatic: a record that satisfies the gap appeared; arc/gaps.py, not an intervention)"


def want_of(gap: dict, spec: dict) -> dict:
    """What would satisfy a gap: the record's own `want` when it carries one, else (older gaps) from the run's spec."""
    if gap.get("want"):
        return dict(gap["want"])
    hw = spec.get("hardware") or {}
    return {"benchmark": "fixed", "engine": "resin", "model": spec.get("model"), "gpu": hw.get("gpu"),
            "count": hw.get("count"), "setting": spec.get("setting"),
            "loads": list((spec.get("workload") or {}).get("conc") or [])}


def satisfies(want: dict, run_spec: dict, rec: dict) -> dict | None:
    """The point of `rec` (a ledger record of run `run_spec`'s benchmark stream) that satisfies `want`, or None."""
    hw = run_spec.get("hardware") or {}
    if rec.get("kind") != "load_done" or rec.get("benchmark") != want.get("benchmark", "fixed"):
        return None
    if rec.get("engine") != want.get("engine", "resin"):
        return None
    if run_spec.get("model") != want.get("model") or hw.get("gpu") != want.get("gpu") or hw.get("count") != want.get("count"):
        return None
    named = rec.get("named_setting") or {}
    if (named.get("name") or None) != (want.get("setting") or None) or named.get("gate") == "failed":
        return None
    if rec.get("synthetic_al"):  # a forced acceptance length measures something else than the engine as it serves
        return None
    loads = set(want.get("loads") or [])
    for p in rec.get("points") or []:
        if (p.get("valid") is True and p.get("fixed_benchmark") is not False and (p.get("tput_per_gpu") or 0) > 0
                and (not loads or p.get("conc") in loads)):
            return p
    return None


def _homes() -> list[Path]:
    from arc import stages_app
    return stages_app.homes()


def _spec(run_dir: Path) -> dict:
    try:
        return json.loads((run_dir / "spec.json").read_text())
    except (OSError, ValueError):
        return {}


def _lines(path: Path) -> list[dict]:
    try:
        return [json.loads(ln) for ln in path.read_text().splitlines() if ln.strip()]
    except (OSError, ValueError):
        return []


def find(want: dict, homes: list[Path] | None = None) -> dict | None:
    """The newest record in any home that satisfies `want`: {run, ref, home, sha, t, point}."""
    best = None
    for h in homes or _homes():
        for f in (h / "runs").glob("*/ledger/benchmark.jsonl"):
            rd = f.parent.parent
            if rd.name.endswith("-dry"):
                continue
            spec = _spec(rd)
            if spec.get("dry_run"):
                continue
            for line in _lines(f):
                rec = line.get("rec") or {}
                p = satisfies(want, spec, rec)
                if p is not None and (best is None or str(rec.get("t")) > best["t"]):
                    best = {"run": rd.name, "ref": f"benchmark:{line['sha'][:16]}", "home": str(h), "sha": line["sha"],
                            "t": str(rec.get("t")), "point": {k: p.get(k) for k in ("conc", "tput_per_gpu", "p90_ttft",
                                                                                       "p90_intvty", "valid")},
                            "setting": (rec.get("named_setting") or {}).get("name"), "app_id": rec.get("app_id")}
    return best


@contextlib.contextmanager
def _home(home: Path):
    """Write to a run in another home: the ledger and the launcher's runs folder point there for the block."""
    from arc import runs
    old = (ledger.ROOT, runs.RUNS)
    ledger.ROOT, runs.RUNS = home, home / "runs"
    try:
        yield
    finally:
        ledger.ROOT, runs.RUNS = old


def close(run_dir: Path, homes: list[Path] | None = None, dry: bool = False) -> list[dict]:
    """Close every open gap of one run that a record now satisfies; returns what it closed (or would, with dry)."""
    from arc import runs
    home, rid = run_dir.parent.parent, run_dir.name
    ctl = [ln.get("rec") or {} for ln in _lines(run_dir / "ledger" / "control.jsonl")]
    open_ = runs.gaps_of(ctl)
    if not open_:
        return []
    spec, done = _spec(run_dir), []
    basis = [r for r in ctl if r.get("kind") == "builds_on"]
    for gid, gap in open_.items():
        if gid != "v0-baseline":
            continue
        hit = find(want_of(gap, spec), homes)
        if hit is None:
            continue
        done.append({"run": rid, "gap": gid, "by": hit})
        if dry:
            continue
        v0 = {"run": hit["run"], "ref": hit["ref"], "ok": True, "home": hit["home"], "kind": "load_done", "sha": hit["sha"],
              "summary": f"fixed benchmark, our engine, setting {hit['setting']}, {hit['point']['conc']} users: "
                         f"{hit['point']['tput_per_gpu']} tok/s/GPU (app {hit['app_id']})", "automatic": True}
        with _home(home):
            runs.record_basis(rid, {"v0": v0, "v05": (basis[-1].get("v05") if basis else None), "gaps": []}, WHO,
                              f"the gap's record appeared: run {hit['run']} {hit['ref']} ({hit['t']})", automatic=True)
    return done


def close_all(homes: list[Path] | None = None, dry: bool = False) -> list[dict]:
    """Every run in every home with an open gap: close what a record now satisfies."""
    homes = homes or _homes()
    out = []
    for h in homes:
        for f in (h / "runs").glob("*/ledger/control.jsonl"):
            if '"blocking_gap"' in f.read_text():
                out += close(f.parent.parent, homes, dry)
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m arc.gaps")
    ap.add_argument("--dry", action="store_true", help="say what would close, write nothing")
    a = ap.parse_args(argv)
    print(json.dumps(close_all(dry=a.dry), indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
