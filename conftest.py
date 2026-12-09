"""Repository-wide pytest setup: a run's temp folders are removed when its tests pass, and kept when one fails.

Each run gets a fresh, unique --basetemp, /tmp/pytest-of-<user>/run-<time>-<pid>-<random>, so runs going on at the same
time never share or prune each other's folders. pytest.ini sets tmp_path_retention_policy = failed: a passing test's
tmp_path is removed when that test ends. At the end of the session this file removes the run's basetemp as well, unless
a test failed or errored, or the session did not finish normally; then the folder is kept to look into. Before
2026-12-03 every folder was kept, and they filled the disk (97 GB under /tmp/pytest-of-<user>).
A --basetemp you pass yourself is never removed by this file; pytest empties it at the start of a run, so pass only a
path that does not exist yet.
"""
from __future__ import annotations

import getpass
import os
import tempfile
import time
import uuid
from pathlib import Path

import pytest

FRESH_BASETEMP = pytest.StashKey[Path]()


@pytest.hookimpl(tryfirst=True)
def pytest_configure(config: pytest.Config) -> None:
    # no test asks Hugging Face anything, in this process or one it starts: a day of suites hit its rate limit (429), and
    # what a test then saw depended on it. HF_HUB_OFFLINE=0 turns the network back on.
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    # Starlette's TestClient addresses the app as http://testserver; arc/local_guard.py only answers local host names.
    os.environ.setdefault("ARC_ALLOWED_HOSTS", "testserver")
    # the canonical home (arc/canonical.py) is never inherited: a test's home keeps its own state, and a test that wants
    # a canonical home sets ARC_CANONICAL itself
    os.environ.pop("ARC_CANONICAL", None)
    # no test starts a paid invention agent from the app's hook (arc/invent.py): its triggers are recorded, never started;
    # a test that wants a start passes its own spawn
    os.environ.setdefault("ARC_INVENT", "off")
    os.environ.setdefault("ARC_SWEEP", "off")  # nor a fixed-benchmark sweep runner (arc/sweep.py)
    # pytest's own pruning (numbered pytest-N folders beyond the last few, every garbage-* folder) and its `current`
    # symlinks would reach outside this run's folder, into folders of runs still going on: all stay off
    import _pytest.pathlib as _pl
    import _pytest.tmpdir as _td
    _pl._force_symlink = lambda *a, **k: None
    _pl.cleanup_dead_symlinks = lambda *a, **k: None
    _pl.cleanup_numbered_dir = lambda *a, **k: None
    _td.cleanup_dead_symlinks = lambda *a, **k: None
    if config.option.basetemp is not None:
        return
    try:
        user = getpass.getuser()
    except (KeyError, OSError):
        user = str(os.getuid())
    root = Path(os.environ.get("PYTEST_DEBUG_TEMPROOT") or tempfile.gettempdir()) / f"pytest-of-{user}"
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    base = root / f"run-{time.strftime('%Y%m%d-%H%M%S')}-{os.getpid()}-{uuid.uuid4().hex[:8]}"
    config.option.basetemp = str(base)
    config.stash[FRESH_BASETEMP] = base


@pytest.hookimpl(trylast=True)
def pytest_sessionfinish(session: pytest.Session, exitstatus: int) -> None:
    """Remove this run's own basetemp when every test passed (or none ran); keep it when one failed or errored."""
    base = session.config.stash.get(FRESH_BASETEMP, None)
    if base is None or session.testsfailed or exitstatus not in (pytest.ExitCode.OK, pytest.ExitCode.NO_TESTS_COLLECTED):
        return
    from _pytest.pathlib import rm_rf  # makes read-only files writable first (tests that lock folders down)
    try:
        rm_rf(base)
    except OSError:  # best effort, as pytest's own removal of a passing test's tmp_path
        pass
