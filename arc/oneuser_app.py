"""Our DeepSeek engine with one user, next to another project's own numbers: from the `oneuser` records."""
from __future__ import annotations

from arc import ledger


def oneuser(run: str) -> dict | None:
    recs = [r.get("rec", r) for r in ledger.read(run, "oneuser")] if (ledger.ROOT / "runs" / run / "ledger" / "oneuser.jsonl").exists() else []
    ours = [r for r in recs if r.get("kind") == "oneuser_result"]
    ext = [r for r in recs if r.get("kind") == "external_numbers"]
    return {"ours": ours[-1], "external": ext[-1] if ext else None} if ours else None
