"""The one home whose shared state every checkout reads and writes.

Each checkout of the app (the main worktree, and every git worktree of it) runs with its own ARC_HOME, and its runs live
there. Shared state must not be split the same way. Before 2026-12-03 each checkout kept its own state/kb.jsonl:
findings recorded in one checkout never reached runs in another. For example, the v0 lane's checkout had no Inkling
reference record, which main's had. The GPU lease log and the operator's settings were split the same way. Some
checkouts linked these files to main's by hand; the others did not.

    canonical home = $ARC_CANONICAL if set,
                     else the main worktree of the home's git repository (the first entry of `git worktree list`),
                     else the home itself (not a git checkout).

A home under the temp folder never resolves outside it, so a test's throwaway home keeps its own state.
`python -m arc.kb stranded` lists records that older per-checkout stores still hold, and `adopt` appends them here.

Shared (SHARED, under <canonical home>/state/):
  kb.jsonl            the knowledge base's store (arc/kb/store.py)
  gpu_leases.jsonl    the GPU lease log: the machine-wide GPU cap (arc/gpu_lease.py)
  operator.json       the operator's settings (GPU cap, KB provenance, prices, owners, config search)
  billing_cache.json  the cached Modal billing report (arc/spend.py)
  alert_secrets.json  the signing secrets of alert subscriptions (arc/alerts.py), mode 600
  members.json        the hashes of members' tokens and sessions (arc/accounts.py), mode 600

Per home on purpose:
  orchestrator_key, job_verdict_key, operator_secret, serve_auth.json
      signing and serving keys. Records already in a home's runs are signed with that home's key, so moving the key
      would invalidate them.
  heads/          each run's ledger anchors, kept next to the run.
  decode_rows/, gpu_smoke/, stability/, resin_gpu_tests/, snapshots/
      output of probes and tests run from that checkout.
"""
from __future__ import annotations

import os
import subprocess
import tempfile
from pathlib import Path

ENV = "ARC_CANONICAL"
SHARED = ("kb.jsonl", "gpu_leases.jsonl", "operator.json", "billing_cache.json", "alert_secrets.json",
          "members.json")
_cache: dict[tuple[str, str], Path] = {}


def _main_worktree(root: Path) -> Path | None:
    """The first entry of `git worktree list` for root's repository, or None when root is not in a git checkout."""
    try:
        out = subprocess.run(["git", "-C", str(root), "worktree", "list", "--porcelain"], capture_output=True,
                             text=True, timeout=20)
    except (OSError, subprocess.SubprocessError):
        return None
    if out.returncode != 0:
        return None
    first = next((ln[len("worktree "):] for ln in out.stdout.splitlines() if ln.startswith("worktree ")), None)
    return Path(first) if first else None


def _under(p: Path, base: Path) -> bool:
    try:
        p.resolve().relative_to(base.resolve())
        return True
    except ValueError:
        return False


def home(root: Path | str) -> Path:
    """The canonical home for a checkout's home `root` (see the module docstring). Cached per root and setting."""
    root = Path(root)
    env = os.environ.get(ENV, "").strip()
    key = (str(root), env)
    if key not in _cache:
        if env:
            out = Path(env)
        else:
            main = _main_worktree(root) if root.exists() else None
            tmp = Path(tempfile.gettempdir())
            out = root if main is None or (_under(root, tmp) and not _under(main, tmp)) else main
        _cache[key] = out
    return _cache[key]


def state(name: str, root: Path | str) -> Path:
    """The path of a shared state file: `<canonical home>/state/<name>`. Only the names in SHARED are shared."""
    if name not in SHARED:
        raise ValueError(f"{name!r} is not shared state (shared: {', '.join(SHARED)})")
    return home(root) / "state" / name
