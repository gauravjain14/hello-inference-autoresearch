"""The shared step runner (arc/steps.py): a step's true exit code and duration on the record, a chain that stops at the
first failure, and no start from a checkout with uncommitted changes unless a reason is given."""
from __future__ import annotations

import subprocess
import sys

from arc import steps


def test_the_steps_own_exit_code_is_logged_and_a_chain_stops_at_the_first_failure(tmp_path, monkeypatch):
    monkeypatch.setattr(steps, "dirty", lambda cwd: [])
    log = tmp_path / "chain.log"
    rc = steps.chain([("ok", [sys.executable, "-c", "print('hi')"]),
                      ("fails", [sys.executable, "-c", "import sys; sys.exit(3)"]),
                      ("never", [sys.executable, "-c", "print('never printed')"])], log, cwd=tmp_path)
    text = log.read_text()
    assert rc == 3 and "step ok end rc=0" in text and "step fails end rc=3" in text  # not date's status: the step's
    assert "never printed" not in text and "chain stopped after fails (rc=3); not run: never" in text and "hi" in text
    assert steps.chain([("a", [sys.executable, "-c", "import sys; sys.exit(4)"]), ("b", [sys.executable, "-c", "pass"])],
                       log, cwd=tmp_path, keep_going=True) == 4 and "step b end rc=0" in log.read_text()


def test_a_dirty_checkout_is_refused_unless_a_reason_is_given(tmp_path):
    repo = tmp_path / "repo"
    (repo / "arc").mkdir(parents=True)
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    (repo / "arc" / "x.py").write_text("x = 1\n")
    subprocess.run(["git", "-C", str(repo), "add", "-A"], check=True)
    subprocess.run(["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "x"], check=True)
    (repo / "arc" / "x.py").write_text("x = 2\n")  # an edit in what jobs run
    log = tmp_path / "s.log"
    assert steps.run([sys.executable, "-c", "pass"], log, "job", cwd=repo) == steps.REFUSED
    assert "step job refused why=uncommitted changes" in log.read_text() and "arc/x.py" in log.read_text()
    assert steps.run([sys.executable, "-c", "pass"], log, "job", cwd=repo, dirty_ok="testing the guard") == 0
    assert "dirty_ok='testing the guard'" in log.read_text()


def test_the_command_line(tmp_path, monkeypatch):
    monkeypatch.setattr(steps, "dirty", lambda cwd: [])
    log = tmp_path / "c.log"
    assert steps.main(["chain", "--log", str(log), "--cwd", str(tmp_path), "--step",
                       f"one={sys.executable} -c 'import sys; sys.exit(5)'"]) == 5
    assert steps.main(["run", "--log", str(log), "--cwd", str(tmp_path), "--name", "two", "--", sys.executable, "-c", "pass"]) == 0
    assert "step one end rc=5" in log.read_text() and "step two end rc=0" in log.read_text()
