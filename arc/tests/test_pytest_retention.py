"""The repository's pytest setup removes a run's temp folders when its tests pass and keeps them when one fails (kept
folders filled the disk on 2026-12-03). Each case runs a small pytest session in a subprocess with this repository's
conftest.py and pytest.ini (and the engine's own), under a temp root of its own. CPU only.

    /home/gaurav/anaconda3/bin/python -m pytest -q arc/tests/test_pytest_retention.py
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
TESTS = '''
import os


def test_writes_and_passes(tmp_path):
    (tmp_path / "out.txt").write_text("x")


def test_locks_a_folder_and_passes(tmp_path):
    d = tmp_path / "keys"
    d.mkdir()
    (d / "key.pub").write_text("k")
    os.chmod(d, 0o500)  # read-only, as the job-key tests leave it


def test_maybe_fails(tmp_path):
    (tmp_path / "evidence.txt").write_text("look here")
    assert os.environ.get("FAIL") != "1"
'''


def _session(tmp_path: Path, setup: str, fail: bool) -> tuple[int, list[Path]]:
    """Run the small suite with one of the repository's pytest setups; return its exit code and the run folders left."""
    proj = tmp_path / "proj"
    proj.mkdir()
    if setup == "root":
        shutil.copy(REPO / "conftest.py", proj / "conftest.py")
        shutil.copy(REPO / "pytest.ini", proj / "pytest.ini")
    else:  # the engine's: its conftest stubs optional CUDA packages, and its settings live in pyproject.toml
        shutil.copy(REPO / "engine" / "resin" / "conftest.py", proj / "conftest.py")
        shutil.copy(REPO / "engine" / "resin" / "pyproject.toml", proj / "pyproject.toml")
    (proj / "test_small.py").write_text(TESTS)
    temproot = tmp_path / "temproot"
    temproot.mkdir()
    env = {**os.environ, "PYTEST_DEBUG_TEMPROOT": str(temproot), "FAIL": "1" if fail else "0"}
    env.pop("PYTEST_ADDOPTS", None)
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-o", "pythonpath=",
                        "test_small.py"], cwd=proj, env=env, capture_output=True, text=True, timeout=300)
    return r.returncode, sorted(temproot.glob("pytest-of-*/run-*"))


@pytest.mark.parametrize("setup", ["root", "engine"])
def test_a_passing_run_leaves_no_temp_folder(tmp_path, setup):
    rc, left = _session(tmp_path, setup, fail=False)
    assert rc == 0
    assert left == []  # read-only folders included


@pytest.mark.parametrize("setup", ["root", "engine"])
def test_a_failing_run_keeps_only_the_failing_tests_folder(tmp_path, setup):
    rc, left = _session(tmp_path, setup, fail=True)
    assert rc == 1 and len(left) == 1
    kept = {p.name for p in left[0].iterdir()}
    assert "test_maybe_fails0" in kept and "test_writes_and_passes0" not in kept, kept  # passing tests' folders go
    # pytest's own removal of a passing test's folder can't reach into a folder the test made read-only; that remnant
    # stays only in a run that is kept anyway (a passing run removes it at the end)
    assert kept <= {"test_maybe_fails0", "test_locks_a_folder_and_passes0"}, kept
    assert (left[0] / "test_maybe_fails0" / "evidence.txt").read_text() == "look here"
    for p in left[0].rglob("*"):  # this test's own cleanup can remove what the session kept
        if p.is_dir():
            p.chmod(0o700)


def test_a_basetemp_the_caller_passes_is_never_removed_at_the_end(tmp_path):
    proj = tmp_path / "proj"
    proj.mkdir()
    shutil.copy(REPO / "conftest.py", proj / "conftest.py")
    shutil.copy(REPO / "pytest.ini", proj / "pytest.ini")
    (proj / "test_small.py").write_text("def test_one(tmp_path_factory):\n    tmp_path_factory.mktemp('mine')\n")
    given = tmp_path / "given"
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", f"--basetemp={given}",
                        "test_small.py"], cwd=proj, capture_output=True, text=True, timeout=300)
    assert r.returncode == 0 and given.is_dir() and (given / "mine0").is_dir()
