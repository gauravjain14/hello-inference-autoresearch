"""Per-(model, hardware, count, regime) compiled engine targets for Arc · Neon.

Each leaf target directory under `targets/<model>/<gpu>x<count>/<precision>_<parallelism>_<ctx>/`
is self-contained (copy-over-couple): it owns its own compiled engine manifest, scheduling policy,
KV tiering rules, formal invariants, and any specialized runtime/kernel overrides without coupling
to or breaking other targets. `engine/resin/` remains the clean base template.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

TARGETS_ROOT = Path(__file__).resolve().parent


def list_targets() -> list[dict[str, Any]]:
    """Return every discovered leaf `target.json` manifest sorted by target_id."""
    out: list[dict[str, Any]] = []
    for manifest in sorted(TARGETS_ROOT.glob("*/*/*/target.json")):
        data = json.loads(manifest.read_text())
        data.setdefault("path", str(manifest.parent.relative_to(TARGETS_ROOT.parent)))
        out.append(data)
    return out


def load_target(target_id: str) -> dict[str, Any]:
    """Load a target manifest by `target_id` or relative directory path."""
    for item in list_targets():
        if item.get("target_id") == target_id or item.get("path") == target_id:
            return item
    raise KeyError(f"unknown target: {target_id!r}")
