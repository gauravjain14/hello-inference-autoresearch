"""A run's collective communication, for the Run page (GET /app/runs/{rid}/comm): every recorded window's comm accounting
(arc/comm_accounting.py, written per profile window as recorded.comm_split.accounting, or by the engine job as
step.comm.by_regime), newest per regime, each with its file. Per collective kind: bus bandwidth achieved against the
probed link peak, transfer and waiting per step, each GPU's waiting before its collectives (skew), exposed against
hidden time, and seconds per hour lost (skew, exposed transfer, under bandwidth). Nothing is computed here that the
accounting did not record; a field it did not record is absent, and the page says not measured.
"""
from __future__ import annotations

import json
from pathlib import Path

from arc import stages_app

MAX_FILES = 400   # the JSON files read per run (profiles and engine results), newest first


def _windows(obj, where: str):
    """Yield (regime, accounting, where) from a profile file's windows or an engine result's step.comm.by_regime."""
    if isinstance(obj, dict):
        for i, w in enumerate(obj.get("windows") or []):
            acc = ((w.get("recorded") or {}).get("comm_split") or {}).get("accounting") if isinstance(w, dict) else None
            if isinstance(acc, dict) and acc.get("collectives"):
                yield str(w.get("regime") or w.get("what") or w.get("name") or f"window {i}"), acc, f"{where} windows[{i}]"
        by = ((obj.get("step") or {}).get("comm") or {}).get("by_regime") if isinstance(obj.get("step"), dict) else None
        if isinstance(by, dict):
            for regime, acc in by.items():
                if isinstance(acc, dict) and acc.get("collectives"):
                    yield str(regime), acc, f"{where} step.comm.by_regime[{regime}]"


def comm(run: str) -> dict:
    rd = stages_app.run_dir(run)
    if not rd:
        return {"run": run, "windows": [], "why": "no such run"}
    files = sorted([*rd.glob("profile/**/*.json"), *rd.glob("artifacts/**/result*.json"), *rd.glob("artifacts/**/resin*.json")],
                   key=lambda f: f.stat().st_mtime, reverse=True)[:MAX_FILES]
    newest: dict = {}
    for f in files:
        try:
            obj = json.loads(f.read_text())
        except (OSError, ValueError):
            continue
        rel = str(f.relative_to(rd.parent.parent))
        for regime, acc, where in _windows(obj, rel):
            if regime not in newest:   # files are newest first
                newest[regime] = {"regime": regime, "t": f.stat().st_mtime, "source": where, **_shape(acc)}
    return {"run": run, "windows": sorted(newest.values(), key=lambda w: w["regime"]),
            "why": None if newest else "no collective accounting recorded for this run yet (arc/comm_accounting.py, per profile window)"}


def _shape(acc: dict) -> dict:
    """The accounting as the page shows it: per kind, the collectives' rows summed; per GPU, waiting and exposed time."""
    kinds: dict = {}
    for name, r in (acc.get("collectives") or {}).items():
        k = kinds.setdefault(r.get("kind") or "other", {"kind": r.get("kind") or "other", "names": [], "transfer_ms": 0.0, "skew_ms": 0.0,
                                                         "exposed_transfer_ms": 0.0, "wait_ms": {}, "exposed_ms": {}, "hidden_ms": {},
                                                         "bus_gbs": None, "peak_gbs": None, "under_bandwidth_ms": None})
        k["names"].append(name)
        for key in ("transfer_ms", "skew_ms", "exposed_transfer_ms"):
            k[key] = round(k[key] + float(r.get(key) or 0), 4)
        for key in ("wait_ms", "exposed_ms", "hidden_ms"):
            for rank, v in (r.get(key) or {}).items():
                k[key][str(rank)] = round(k[key].get(str(rank), 0.0) + float(v or 0), 4)
        if r.get("bus_gbs") is not None:   # the slowest collective of the kind, against its peak
            if k["bus_gbs"] is None or r["bus_gbs"] < k["bus_gbs"]:
                k["bus_gbs"], k["peak_gbs"] = r["bus_gbs"], r.get("peak_gbs")
        if r.get("under_bandwidth_ms") is not None:
            k["under_bandwidth_ms"] = round((k["under_bandwidth_ms"] or 0) + float(r["under_bandwidth_ms"]), 4)
    return {"world": acc.get("world"), "steps": acc.get("steps"), "per_step": acc.get("per_step"), "lost_s_per_h": acc.get("lost_s_per_h"),
            "under_bandwidth": acc.get("under_bandwidth"), "kinds": sorted(kinds.values(), key=lambda k: -(k["transfer_ms"] + k["skew_ms"]))}
