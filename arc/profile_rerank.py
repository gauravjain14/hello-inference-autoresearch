"""Rank a finished v1 run's saved profile again with the code as it is now (no GPU): each window's kernels by the kinds of
work the run's own ncu jobs measured, against v0.5's bound for the shape it ran. Writes artifacts/profile_rerank.json beside
the run's own profile_summary.json (which stays as the run wrote it) and a ledger line (stream profile, kind
profile_reranked) naming the code commit.

    ARC_HOME=<home> python -m arc.profile_rerank <run id>
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from arc import ledger
from arc import orchestrator as O
from arc.spec import RunSpec


def rerank(rid: str) -> dict:
    o = O.Orchestrator.__new__(O.Orchestrator)
    o.rid, o.dir = rid, ledger.ROOT / "runs" / rid
    o.spec = RunSpec(**json.loads((o.dir / "spec.json").read_text()))
    o.read = lambda stream: ledger.read(rid, stream)
    d = o.profile_summary(out_name="profile_rerank.json")
    windows = [w for s in d["scenarios"] for w in s.get("windows") or []]
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=Path(O.__file__).resolve().parents[1],
                            capture_output=True, text=True).stdout.strip() or None
    valid = sum(1 for w in windows if w.get("ranking_valid"))
    ledger.append(rid, "profile", {"kind": "profile_reranked", "file": "artifacts/profile_rerank.json", "commit": commit,
                                   "kinds_from": d.get("kinds_from"), "windows": len(windows), "valid": valid,
                                   "summary": f"reranked with code {commit}: {valid} of {len(windows)} windows have a valid "
                                              f"ranking (kinds from {', '.join(d.get('kinds_from') or []) or 'name groups'})"})
    return d


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: python -m arc.profile_rerank <run id>")
    out = rerank(sys.argv[1])
    print(json.dumps({"kinds_from": out.get("kinds_from"),
                      "windows": [(s["scenario"], s["job"], w.get("k"), w.get("ranking_valid"), (w.get("ranking") or [{}])[0].get("row"))
                                  for s in out["scenarios"] for w in s.get("windows") or []]}, indent=1))
