"""Portable environment, toolchain, and optional sibling-repository path resolution for Arc.

All runtime Python/Modal/CLI/repo lookups go through this module instead of hardcoded workstation paths:
  - Python interpreter:  $ARC_PYTHON  -> sys.executable -> PATH python3
  - Modal CLI:           $ARC_MODAL   -> sibling of sys.executable -> PATH modal
  - Agent CLIs:          $ARC_AGY / $ARC_CLAUDE / $ARC_CODEX -> PATH -> ~/.local/bin/<name>
  - Optional sibling repos (never required to clone, run the console, or launch GPU jobs):
      * inference-observe:          $ARC_IO_REPO  -> optional local sibling checkout -> None
      * kernel-autoresearch-public: $ARC_KAR_REPO -> optional local sibling checkout -> None
  - User config file (written by ./scripts/setup.sh, chmod 600, outside git):
      $ARC_CONFIG_FILE or ~/.config/arc/env
"""
from __future__ import annotations

import os
import re
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
USER_CONFIG_PATH = Path(os.environ.get("ARC_CONFIG_FILE") or (Path.home() / ".config" / "arc" / "env"))

_ENV_LINE = re.compile(r'^\s*(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*)\s*$')


def load_user_env(*, override: bool = False) -> dict[str, str]:
    """Load KEY=VALUE entries from ~/.config/arc/env without clobbering explicit shell env vars."""
    loaded: dict[str, str] = {}
    if not USER_CONFIG_PATH.is_file():
        return loaded
    try:
        lines = USER_CONFIG_PATH.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return loaded
    for raw in lines:
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        m = _ENV_LINE.match(line)
        if not m:
            continue
        key, val = m.group(1), m.group(2).strip()
        if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
            val = val[1:-1]
        loaded[key] = val
        if override or not os.environ.get(key):
            os.environ[key] = val
    return loaded


def python_bin() -> str:
    """Resolve the active Python interpreter cleanly."""
    if env := os.environ.get("ARC_PYTHON", "").strip():
        return env
    if sys.executable:
        return sys.executable
    return shutil.which("python3") or shutil.which("python") or "python3"


def modal_bin() -> str:
    """Resolve the Modal CLI cleanly (sibling of active Python, then PATH)."""
    if env := os.environ.get("ARC_MODAL", "").strip():
        return env
    if sys.executable:
        sib = Path(sys.executable).parent / "modal"
        if sib.is_file():
            return str(sib)
    return shutil.which("modal") or "modal"


def cli_bin(name: str, env_var: str = "") -> str:
    """Resolve an external agent CLI binary (agy, claude, codex) portably."""
    if env_var:
        if env := os.environ.get(env_var, "").strip():
            return env
    if found := shutil.which(name):
        return found
    local = Path.home() / ".local" / "bin" / name
    if local.is_file():
        return str(local)
    return name


def kar_repo() -> Path | None:
    """Optional kernel-autoresearch-public checkout, if installed locally or configured via ARC_KAR_REPO."""
    if env := os.environ.get("ARC_KAR_REPO", "").strip():
        p = Path(env).expanduser()
        return p if p.is_dir() else None
    for cand in (ROOT.parent / "kernel-autoresearch-public", ROOT / "vendor" / "kernel-autoresearch-public"):
        if cand.is_dir():
            return cand
    return None


def io_repo() -> Path | None:
    """Optional inference-observe checkout (diagnostic tap/proxy), if installed locally or configured via ARC_IO_REPO."""
    if env := os.environ.get("ARC_IO_REPO", "").strip():
        p = Path(env).expanduser()
        return p if p.is_dir() else None
    for cand in (
        ROOT / "vendor" / "inference-observe",
        ROOT.parent / "inference-observe",
        ROOT.parent.parent / "inference" / "inference-observe",
    ):
        if cand.is_dir():
            return cand
    return None


# Auto-load user config once on import so CLI modules (`python -m arc.launcher`, etc.) work out of the box.
load_user_env(override=False)
