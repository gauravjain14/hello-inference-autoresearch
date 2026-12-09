"""The full test suite of any commit, on Modal CPU containers (no GPU), in parallel shards: no load on the workstation.

    python -m infra.suite_modal <commit> [--shards N] [--out DIR] [--against COMMIT|SUMMARY] [--only PART...]

What it runs: every arc/tests/test_*.py and infra/h200/tests/test_*.py of `git archive <commit>` (the committed tree
only, nothing from any working tree). Files are split into N shards (default 24) by their recorded duration (longest
first, each to the least loaded shard; a file longer than one shard's share is cut into slices, every k-th test of it).
Each shard is an 8-CPU container with the packages pinned in infra/suite_requirements.txt (the workstation's test
environment). The container mirrors the workstation where tests depend on it:
  - the repository is unpacked at the main checkout's path and made a one-commit git repository (tests clone it);
  - the Python the code names (arc.agents.PY) is a real installation at that path (the bwrap sandbox runs it by path);
  - pytest runs as an unprivileged user of the same name and id (a test that locks a folder down would pass as root),
    with a git identity, init.defaultBranch main and a /run/user/<id> folder, as the workstation's login has;
  - checkouts outside the repository that the code names are there too, from their committed HEAD: kernel-autoresearch
    (arc.agents.KAR_REPO; the summary names its commit).
It has no GPU and nothing git does not hold (data/, runs/, state/); tests that need those skip with pytest's reason, or
are listed in LOCAL_ONLY and run on the workstation after the shards (a `git archive` in a temporary folder, at low
priority; they are short). The output of each shard also streams to its container's log (modal app logs <app>).

Written to logs/suite_modal/<commit>/ of the main checkout: summary.md and summary.json (passed, failed, errors and
skipped per file; every failing test's output; wall time, in all and per shard), each shard's junit file and log, the
workstation part's (local.xml, local.log), and the shard list (shards.json). With --against, each failing test is
marked as failing there too or new. After a run the measured per-file durations update logs/suite_modal/durations.json, which the next run
splits by.

Not run (listed in the summary): the app's browser checks (app/scripts/*.mjs), which drive a browser against the app
and the launcher served on the workstation; the engine's Rust/CUDA tests (infra/launcher/resin_cpu_tests.py builds and
tests Resin on a CPU container; resin_gpu_tests.py needs a GPU).

Exit status: 0 every test passed, 1 a test failed or errored, 2 a shard did not finish (its log says why).
"""
from __future__ import annotations

import argparse
import contextlib
import getpass
import io
import json
import math
import os
import re
import signal
import subprocess
import sys
import threading
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
TEST_DIRS = ("arc/tests", "infra/h200/tests")
# Not run on Modal: they need a browser and the app and launcher served on the workstation. Listed in every summary.
BY_DESIGN = {"app/scripts/evaluate.mjs": "the app's browser check: Playwright against the app served at APP_URL",
             "app/scripts/steer-staged.mjs": "the app's steer-staged browser check: Playwright against a staged launcher"}
# Run on the workstation, not on Modal (deselected there): tests that read files git does not hold, from the main
# checkout (ledger.ROOT). After the shards, these run here on the commit's own code (a `git archive` in a temporary
# folder), at low priority; they are short.
LOCAL_ONLY = {"arc/tests/test_kb.py::test_every_seed_evidence_link_resolves_or_is_uncheckable_here":
              "the seed's evidence links name data/ files (data/ is not in git); they are read from the main checkout",
              "arc/tests/test_planner.py::test_residuals_vanish_on_points_the_model_itself_generated":
              "reads InferenceX's data/infx (data/ is not in git) from the main checkout",
              "arc/tests/test_flagship_state.py::test_with_a_job_it_says_which":
              "the flagship page reads InferenceX's data/infx (data/ is not in git) from the main checkout",
              "arc/tests/test_flagship_state.py::test_with_no_job_of_its_own_it_is_idle_however_new_its_records_are":
              "the flagship page reads InferenceX's data/infx (data/ is not in git) from the main checkout",
              "arc/tests/test_stages_v05_v1.py::test_the_plan_phase_of_v05_and_v1_writes_each_scenarios_bound_before_any_measurement":
              "the bounds use the measured H200 read bandwidth of the KB store, state/kb.jsonl (not in git), in the main checkout",
              "arc/tests/test_stages_v05_v1.py::test_the_profile_phase_runs_its_jobs_from_saved_params_and_sets_each_scenario_beside_its_bound":
              "the bounds use the measured H200 read bandwidth of the KB store, state/kb.jsonl (not in git), in the main checkout",
              "arc/tests/test_parallelism.py::test_the_message_model_matches_the_engines_profile":
              "reads the measured hardware findings of the KB store, state/kb.jsonl (not in git), in the main checkout",
              "arc/tests/test_parallelism.py::test_the_page_says_where_each_number_is_from":
              "reads the measured hardware findings of the KB store, state/kb.jsonl (not in git), in the main checkout",
              "arc/tests/test_reliability.py::test_a_copy_or_the_router_that_dies_fails_its_point_and_every_copy_restarts_as_it_was":
              "the job reads the GPUs' memory with nvidia-smi (the workstation has a GPU; a Modal CPU container has none)",
              "arc/tests/test_reliability.py::test_one_engine_restarts_on_its_own_port_without_a_router":
              "the job reads the GPUs' memory with nvidia-smi (the workstation has a GPU; a Modal CPU container has none)"}
VOLUME = "arc-suite-src"  # one gzipped `git archive` per commit, uploaded once and read by every shard
# (`<sha>.tar.gz` names on the volume are from a first try that archived infra/ alone: never read)


def archive_name(sha: str) -> str:
    return f"tree-{sha}.tar.gz"


SHARD_TIMEOUT_S = 3300  # pytest in one shard; the container's own limit is 3600 s
UNKNOWN_S = 30.0  # a file with no recorded duration is planned as this long

app = modal.App("arc-suite")
# The workstation's user and the Python installation the code names (arc.agents.PY's): the image has both, at the same
# path, a real installation rather than a link. The sandbox (arc/sandbox.py) mounts the folder PY resolves into and runs
# PY by its own path, so a link to /usr/local would be missing inside it.
USER, UID = os.environ.get("ARC_SUITE_USER", "arc"), 1000
PY_HOME = os.environ.get("ARC_SUITE_PY_HOME", "/opt/arc-python")
image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git", "bubblewrap", "procps")
    .pip_install("torch==2.5.0", index_url="https://download.pytorch.org/whl/cpu")
    .pip_install_from_requirements(str(HERE / "suite_requirements.txt"))
    .run_commands(f"useradd -m -u {UID} -s /bin/bash {USER}",
                  f"mkdir -p {PY_HOME} && cp -a /usr/local/. {PY_HOME}/",
                  f"cd {PY_HOME}/bin && for n in python python3; do [ -e $n ] || ln -s python3.11 $n; done",
                  f"{PY_HOME}/bin/python -c 'import sys, torch, fastapi; assert sys.prefix == \"{PY_HOME}\", sys.prefix'")
)
# the user's git settings that tests rely on (the workstation's ~/.gitconfig without its name and address)
GITCONFIG = "[user]\n\tname = suite\n\temail = suite@localhost\n[init]\n\tdefaultBranch = main\n"
src_volume = modal.Volume.from_name(VOLUME, create_if_missing=True, version=2)

# Loaded into each shard's pytest (-p suite_slice): keeps only this shard's slices of a file that was cut into k
# slices (the tests of the file in collection order, every k-th one from slice i).
SLICE_PLUGIN = '''
import json, os

def pytest_collection_modifyitems(config, items):
    spec = json.loads(os.environ.get("SUITE_SLICES") or "{}")
    if not spec:
        return
    keep, drop, seen = [], [], {}
    for item in items:
        path = item.nodeid.split("::")[0]
        if path in spec:
            n = seen.get(path, 0)
            seen[path] = n + 1
            (keep if n % spec[path]["of"] in spec[path]["slices"] else drop).append(item)
        else:
            keep.append(item)
    if drop:
        config.hook.pytest_deselected(items=drop)
        items[:] = keep
'''


@app.function(image=image, cpu=8.0, memory=16384, timeout=3600, volumes={"/src": src_volume})
def run_shard(sha: str, index: int, items: list[dict], repo: str, python: str, user: str, uid: int,
              extras: list[list[str]]) -> dict:
    """Unpack the commit at `repo` (and each [archive, path] of `extras` at its path), then run this shard's test files
    (or slices of them) as `user`."""
    import shutil
    import tarfile
    t0 = time.time()
    home = f"/home/{user}"
    if subprocess.run(["id", "-u", user], capture_output=True).returncode != 0:
        subprocess.run(["useradd", "-m", "-u", str(uid), "-s", "/bin/bash", user], check=True)
    Path(repo).mkdir(parents=True, exist_ok=True)
    with tarfile.open(f"/src/{archive_name(sha)}") as tar:
        tar.extractall(repo, filter="tar")
    for name, path in extras:
        Path(path).mkdir(parents=True, exist_ok=True)
        with tarfile.open(f"/src/{name}") as tar:
            tar.extractall(path, filter="tar")
    if not Path(python).exists():  # a commit that names another interpreter than the image's (PY_HOME): a link
        Path(python).parent.mkdir(parents=True, exist_ok=True)
        for name in (Path(python).name, "python", "python3"):
            link = Path(python).parent / name
            if not link.exists():
                link.symlink_to(sys.executable)
    plugin = Path("/opt/suite_slice")
    plugin.mkdir(parents=True, exist_ok=True)
    (plugin / "suite_slice.py").write_text(SLICE_PLUGIN)
    # the user's own: the home folder, the repository and the outside checkouts (not the Python installation)
    mine = [repo, *(p for _, p in extras)]
    between = {str(q) for p in mine for q in Path(p).parents if q == Path(home) or Path(home) in q.parents}
    Path(home, ".gitconfig").write_text(GITCONFIG)
    run_dir = Path(f"/run/user/{uid}")  # the user's runtime folder (XDG_RUNTIME_DIR), as a login on the workstation has
    run_dir.mkdir(parents=True, exist_ok=True)
    os.chown(run_dir, uid, uid)
    run_dir.chmod(0o700)
    subprocess.run(["chown", f"{user}:{user}", *sorted(between), f"{home}/.gitconfig"], check=True)
    subprocess.run(["chown", "-R", f"{user}:{user}", *mine], check=True)
    # Tests clone the repository and list its files with git: the unpacked tree becomes a one-commit repository on a
    # branch named main (the commit's tree; its history is not here)
    as_user = {"user": uid, "group": uid, "extra_groups": []}  # the image has no runuser; Python drops to the user
    git = ["git", "-C", repo, "-c", "user.name=suite", "-c", "user.email=suite@localhost"]
    for args in (["init", "-q", "-b", "main"], ["add", "-A"], ["commit", "-qm", f"git archive {sha}", "--no-verify"]):
        subprocess.run([*git, *args], check=True, capture_output=True, env={"HOME": home, "PATH": "/usr/bin:/bin"},
                       **as_user)
    junit = f"/tmp/junit-{index}.xml"
    files = sorted({it["file"] for it in items})
    slices: dict = {}
    for it in items:
        if it["of"] > 1:
            slices.setdefault(it["file"], {"of": it["of"], "slices": []})["slices"].append(it["slice"])
    env = {"PATH": f"{Path(python).parent}:/usr/local/bin:/usr/bin:/bin", "HOME": home, "USER": user,
           "LOGNAME": user, "LANG": "C.UTF-8", "PYTHONPATH": str(plugin), "SUITE_SLICES": json.dumps(slices),
           "XDG_RUNTIME_DIR": str(run_dir),
           "PYTHONDONTWRITEBYTECODE": "1"}
    argv = [python, "-m", "pytest", "-v", "-rfEs", "-p", "no:cacheprovider", "-p", "suite_slice",
            "-o", "faulthandler_timeout=900",  # a test still running after 15 min: its threads' stacks go to the log
            *(x for node in LOCAL_ONLY for x in ("--deselect", node)),
            "--continue-on-collection-errors",
            "-o", "junit_family=xunit1", f"--junitxml={junit}", *files]
    t1 = time.time()
    # the output also goes to the container's log as it comes (modal app logs <app>: which test a slow shard is in)
    proc = subprocess.Popen(argv, cwd=repo, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                            start_new_session=True, **as_user)
    timer = threading.Timer(SHARD_TIMEOUT_S, lambda: os.killpg(proc.pid, signal.SIGKILL))
    timer.start()
    lines = []
    for line in proc.stdout:
        print(f"[shard {index}] {line}", end="", flush=True)
        lines.append(line)
    rc = proc.wait()
    stopped = not timer.is_alive()
    timer.cancel()
    log = "".join(lines)
    if stopped:
        rc = "timeout"
        log += f"\n--- the shard's pytest was stopped after {SHARD_TIMEOUT_S} s ---\n"
    xml = Path(junit).read_text() if Path(junit).exists() else ""
    shutil.rmtree(repo, ignore_errors=True)  # the container's own copy
    return {"shard": index, "rc": rc, "setup_s": round(t1 - t0, 1), "pytest_s": round(time.time() - t1, 1),
            "junit": xml, "log": log[-5_000_000:]}


# ---- the workstation side ------------------------------------------------------------------------------------
def _git(*args: str, cwd: Path = HERE.parent) -> str:
    return subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True, check=True).stdout.strip()


def main_checkout() -> Path:
    """The main checkout (every worktree shares its logs/ and its path is the one the code names)."""
    return Path(_git("rev-parse", "--path-format=absolute", "--git-common-dir")).parent


def test_files(sha: str) -> list[str]:
    names = _git("ls-tree", "-r", "--full-tree", "--name-only", sha, "--", *TEST_DIRS).splitlines()
    return sorted(n for n in names if Path(n).name.startswith("test_") and n.endswith(".py"))


def load_durations(logs: Path) -> dict[str, float]:
    """Recorded seconds per test file: this machine's last runs, over the committed seed from a run of main."""
    out: dict[str, float] = {}
    for path in (HERE / "suite_durations.json", logs / "durations.json"):
        try:
            out.update(json.loads(path.read_text())["files"])
        except (OSError, ValueError, KeyError):
            pass
    return out


def plan(files: list[str], durations: dict[str, float], shards: int) -> list[list[dict]]:
    """Longest first, each to the least loaded shard; a file longer than one shard's share is cut into slices."""
    est = {f: durations.get(f, UNKNOWN_S) for f in files}
    share = sum(est.values()) / shards
    items = []
    for f, s in est.items():
        k = min(shards, max(1, math.ceil(s / share))) if share > 0 else 1
        items += [{"file": f, "slice": i, "of": k, "est_s": round(s / k, 1)} for i in range(k)]
    out: list[list[dict]] = [[] for _ in range(shards)]
    load = [0.0] * shards
    for it in sorted(items, key=lambda x: -x["est_s"]):
        # slices of one file go to different shards when they can (two slices in one shard only cost a second setup)
        order = sorted(range(shards), key=lambda j: (any(x["file"] == it["file"] for x in out[j]), load[j]))
        j = order[0]
        out[j].append(it)
        load[j] += it["est_s"]
    return [s for s in out if s]


def upload(sha: str, name: str, cwd: Path = HERE.parent) -> None:
    """`git archive` of commit `sha` of the repository at `cwd`, to the volume as `name` (once)."""
    if name in {Path(e.path).name for e in src_volume.listdir("/")}:
        return
    data = subprocess.run(["git", "archive", "--format=tar.gz", sha], cwd=cwd, capture_output=True, check=True).stdout
    with src_volume.batch_upload(force=True) as batch:
        batch.put_file(io.BytesIO(data), f"/{name}")


def named_path(sha: str, pattern: str, default: str) -> str:
    """A path arc/agents.py of the commit names (`PY = "..."`, `KAR_REPO = Path("...")`)."""
    try:
        m = re.search(pattern, _git("show", f"{sha}:arc/agents.py"), re.M)
    except subprocess.CalledProcessError:
        return default
    return m.group(1) if m else default


def outside_checkouts(sha: str) -> list[dict]:
    """The checkouts outside this repository that the code names and the tests use: kernel-autoresearch (KAR_REPO,
    the kernel lane's driver). Each goes to the shards as a `git archive` of its HEAD (what is committed there)."""
    out = []
    default_kar = str(os.environ.get("ARC_KAR_REPO") or (HERE.parents[1] / "kernel-autoresearch-public"))
    path = named_path(sha, r'^KAR_REPO = Path\("([^"]+)"\)', default_kar)
    try:
        head = _git("rev-parse", "HEAD", cwd=Path(path))
    except (subprocess.CalledProcessError, OSError):
        return out  # not on this machine: the tests that need it see it missing, as they would here
    out.append({"path": path, "commit": head, "archive": f"kar-{head}.tar.gz"})
    return out


def run_local_only(sha: str, files: list[str], out: Path) -> dict | None:
    """LOCAL_ONLY's tests of these files, here, on the commit's code: {"rc", "junit", "log", "seconds"}, or None."""
    import tarfile
    import tempfile
    def present(node: str) -> bool:  # the commit has this test (an older or newer commit may not)
        path, name = node.split("::")[0], node.split("::")[-1].split("[")[0]
        try:
            return path in files and re.search(rf"^\s*def {re.escape(name)}\(", _git("show", f"{sha}:{path}"), re.M) is not None
        except subprocess.CalledProcessError:
            return False
    nodes = [n for n in LOCAL_ONLY if present(n)]
    if not nodes:
        return None
    import fcntl
    lock = open(out.parent / "local.lock", "w")  # one workstation part at a time, however many suites run on Modal
    fcntl.flock(lock, fcntl.LOCK_EX)
    t = time.time()
    with lock, tempfile.TemporaryDirectory(prefix=f"suite-local-{sha[:8]}-") as tmp:
        data = subprocess.run(["git", "archive", sha], cwd=HERE.parent, capture_output=True, check=True).stdout
        with tarfile.open(fileobj=io.BytesIO(data)) as tar:
            tar.extractall(tmp, filter="tar")
        junit = Path(tmp) / "junit-local.xml"
        py = named_path(sha, r'^PY = "([^"]+)"', os.environ.get("ARC_PYTHON") or sys.executable)
        proc = subprocess.run(["nice", "-n", "10", py, "-m", "pytest", "-q", "-rfEs", "-p", "no:cacheprovider",
                               "-o", "junit_family=xunit1", f"--junitxml={junit}", *nodes],
                              cwd=tmp, capture_output=True, text=True, timeout=900,
                              env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"})
        xml = junit.read_text() if junit.exists() else ""
        audit = audit_pages(Path(tmp), py, out)
    (out / "local.xml").write_text(xml)
    (out / "local.log").write_text(proc.stdout + proc.stderr)
    return {"rc": proc.returncode, "junit": xml, "log": proc.stdout + proc.stderr, "seconds": round(time.time() - t, 1),
            "audit": audit}


def _serve_and_audit(app_tree: Path, audit_tree: Path, py: str, dest: Path) -> dict:
    """app_api served from `app_tree` on a free local port; `audit_tree`'s arc.audit (read-only) against it; stopped."""
    import socket
    with socket.socket() as so:
        so.bind(("127.0.0.1", 0))
        port = so.getsockname()[1]
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
    srv = subprocess.Popen(["nice", "-n", "10", py, "-m", "uvicorn", "arc.app_api:app", "--host", "127.0.0.1",
                            "--port", str(port), "--log-level", "warning"], cwd=app_tree, env=env,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for _ in range(60):
            try:
                with socket.create_connection(("127.0.0.1", port), timeout=1):
                    break
            except OSError:
                time.sleep(1)
        proc = subprocess.run(["nice", "-n", "10", py, "-m", "arc.audit", "--base", f"http://127.0.0.1:{port}",
                               "--out", str(dest),
                               *(["--read-only"] if "--read-only" in (audit_tree / "arc" / "audit.py").read_text() else [])],
                              cwd=audit_tree, env=env, capture_output=True,
                              text=True, timeout=900)
    finally:
        srv.terminate()
        try:
            srv.wait(timeout=20)
        except subprocess.TimeoutExpired:
            srv.kill()
    try:
        return {"rc": proc.returncode, **json.loads((dest / "latest.json").read_text())}
    except (OSError, ValueError):
        return {"rc": proc.returncode, "error": (proc.stdout + proc.stderr)[-1000:], "findings": None}


def audit_pages(tree: Path, py: str, out: Path) -> dict | None:
    """The app completeness audit (arc/audit.py) of this commit's own data service, and of main's on the same data at
    the same time (the lead, 2026-12-03 20:58: data that lands cannot block good code). Both apps are served from their
    own trees on free local ports over the workstation's real runs (every home); this commit's auditor, read-only (a
    commit not on main must not write to the runs), audits both, back to back. `new` are this commit's findings that
    main's app does not have; `fixed` those of main's that this commit's app does not. None when the commit has no
    auditor or no app_api; not run with an auditor that would write to the runs and has no --read-only."""
    import tarfile
    import tempfile
    if not (tree / "arc" / "audit.py").exists() or not (tree / "arc" / "app_api.py").exists():
        return None
    if "--read-only" not in (tree / "arc" / "audit.py").read_text():
        if "close_all" in (tree / "arc" / "audit.py").read_text():
            return {"rc": None, "error": "this commit's arc.audit writes to the runs (closes gaps) and has no "
                                         "--read-only: not run", "findings": None}
    cand = _serve_and_audit(tree, tree, py, out / "audit")
    key = lambda f: (f["kind"], f["run"], f["stage"], f["field"])  # noqa: E731
    res = {"rc": cand.get("rc"), "counts": cand.get("counts"), "findings": len(cand.get("findings") or []),
           "runs_read": cand.get("runs_read"), "file": str(out / "audit" / "latest.json"), "error": cand.get("error")}
    main_sha = _git("rev-parse", "--verify", "main^{commit}")
    with tempfile.TemporaryDirectory(prefix=f"suite-main-{main_sha[:8]}-") as mt:
        data = subprocess.run(["git", "archive", main_sha], cwd=HERE.parent, capture_output=True, check=True).stdout
        with tarfile.open(fileobj=io.BytesIO(data)) as tar:
            tar.extractall(mt, filter="tar")
        base = _serve_and_audit(Path(mt), tree, py, out / "audit-main") if (Path(mt) / "arc" / "app_api.py").exists() \
            else {"findings": []}
    if cand.get("findings") is None or base.get("findings") is None:
        return {**res, "main": main_sha[:8], "main_error": base.get("error")}
    c, b = {key(f) for f in cand["findings"]}, {key(f) for f in base["findings"]}
    res.update(main=main_sha[:8], main_findings=len(b), new=sorted(c - b), fixed=sorted(b - c),
               main_file=str(out / "audit-main" / "latest.json"))
    return res


def _file_of(case: ET.Element) -> str:
    if case.get("file"):
        return case.get("file")
    cls = case.get("classname") or case.get("name") or "?"
    parts = cls.split(".")
    for n in range(len(parts), 0, -1):  # arc.tests.test_x.TestClass -> arc/tests/test_x.py
        if parts[n - 1].startswith("test_"):
            return "/".join(parts[:n]) + ".py"
    return cls


def parse_junit(xml: str) -> list[dict]:
    """One record per test: file, name, seconds, outcome (passed, failed, error, skipped) and the text pytest wrote."""
    if not xml.strip():
        return []
    out = []
    for case in ET.fromstring(xml).iter("testcase"):
        rec = {"file": _file_of(case), "name": case.get("name", "?"), "seconds": float(case.get("time") or 0),
               "outcomes": [], "text": []}
        for tag in ("failure", "error", "skipped"):
            for el in case.findall(tag):
                rec["outcomes"].append({"failure": "failed", "error": "error", "skipped": "skipped"}[tag])
                rec["text"].append(((el.get("message") or "") + "\n" + (el.text or "")).strip())
        if not rec["outcomes"]:
            rec["outcomes"] = ["passed"]
        out.append(rec)
    return out


TIMINGS = ("dry_run_s",)  # timings a test records as a junit testsuite property (record_testsuite_property)


def timings_of(xmls: list[str]) -> dict[str, list[float]]:
    """The timings the shards' tests recorded (testsuite properties named in TIMINGS, a value or a comma list)."""
    out: dict[str, list[float]] = {}
    for xml in xmls:
        try:
            root = ET.fromstring(xml) if xml else None
        except ET.ParseError:
            continue
        for prop in (root.iter("property") if root is not None else []):
            if prop.get("name") in TIMINGS:
                for v in str(prop.get("value") or "").split(","):
                    try:
                        out.setdefault(prop.get("name"), []).append(float(v))
                    except ValueError:
                        continue
    return out


def timing_flags(timings: dict[str, list[float]], logs: Path, sha: str, n: int = 5, over: float = 1.5) -> list[str]:
    """A timing over `over` times the median of the last `n` suites' (their summary.json "timings" maxima): a raised
    ceiling must not hide a real slowdown (the lead, 2026-12-04)."""
    flags = []
    past = []
    for f in sorted(logs.glob("*/summary.json"), key=lambda p: p.stat().st_mtime, reverse=True):
        if f.parent.name.startswith(sha[:8]):
            continue
        try:
            past.append(json.loads(f.read_text()).get("timings") or {})
        except (OSError, ValueError):
            continue
    for name, vals in timings.items():
        prior = [max(p[name]) for p in past if p.get(name)][:n]
        if vals and prior:
            med = sorted(prior)[len(prior) // 2]
            if max(vals) > over * med:
                flags.append(f"{name}: {max(vals):.0f} s, over {over:g}x the median {med:.0f} s of the last {len(prior)} "
                             f"suites")
    return flags


def summarize(sha: str, subject: str, shards: list[list[dict]], results: dict[int, dict], wall_s: float,
              started: str, outside: list[dict], against: dict | None = None,
              local: dict | None = None) -> tuple[dict, str]:
    def here(t: dict) -> bool:  # a LOCAL_ONLY test: only the workstation's record of it counts
        return any(f"{t['file']}::{t['name']}".startswith(n) for n in LOCAL_ONLY)
    tests = [t for r in results.values() for t in parse_junit(r.get("junit", "")) if not here(t)]
    tests += parse_junit((local or {}).get("junit", ""))
    per_file: dict[str, dict] = {}
    for t in tests:
        f = per_file.setdefault(t["file"], {"passed": 0, "failed": 0, "errors": 0, "skipped": 0, "seconds": 0.0})
        f["seconds"] += t["seconds"]
        for o in set(t["outcomes"]):
            f[{"passed": "passed", "failed": "failed", "error": "errors", "skipped": "skipped"}[o]] += 1
    totals = {k: sum(f[k] for f in per_file.values()) for k in ("passed", "failed", "errors", "skipped")}
    unfinished = sorted(i for i, r in results.items() if r.get("rc") not in (0, 1, 5))
    if local and local.get("rc") not in (0, 1, 5):
        unfinished.append("here")
    planned = {it["file"] for s in shards for it in s}
    missing = sorted(planned - set(per_file))  # a planned file no shard reported (its shard did not finish)
    base_failing = {(f["file"], f["name"]) for f in (against or {}).get("failing", [])}
    failing = [{"file": t["file"], "name": t["name"], "outcomes": t["outcomes"],
                **({"also_fails_on": against["commit"][:8]} if (t["file"], t["name"]) in base_failing else {}),
                "text": "\n\n".join(x for o, x in zip(t["outcomes"], t["text"]) if o != "skipped")[:20000]}
               for t in tests if {"failed", "error"} & set(t["outcomes"])]
    skips: dict[str, int] = {}
    for t in tests:
        if "skipped" in t["outcomes"]:
            reason = t["text"][t["outcomes"].index("skipped")].splitlines()[0][:200] if t["text"] else "?"
            skips[f"{t['file']}: {reason}"] = skips.get(f"{t['file']}: {reason}", 0) + 1
    data = {"commit": sha, "subject": subject, "started": started, "wall_s": round(wall_s, 1), "totals": totals,
            "ok": not totals["failed"] and not totals["errors"] and not unfinished and not missing,
            "shards": [{"shard": i, "files": sorted({it["file"] + (f" [{it['slice'] + 1}/{it['of']}]" if it["of"] > 1
                                                                    else "") for it in s}),
                        "planned_s": round(sum(it["est_s"] for it in s), 1),
                        **{k: results.get(i, {}).get(k) for k in ("rc", "setup_s", "pytest_s")}}
                       for i, s in enumerate(shards)],
            "unfinished_shards": unfinished, "files_not_reported": missing,
            "files": dict(sorted(per_file.items())), "failing": failing, "skips": dict(sorted(skips.items())),
            "skipped_by_design": BY_DESIGN, "outside_checkouts": outside,
            "run_here": {"tests": LOCAL_ONLY, "rc": (local or {}).get("rc"), "seconds": (local or {}).get("seconds")},
            "page_audit": (local or {}).get("audit"),
            "against": (against or {}).get("commit"),
            "new_failures": sum(1 for f in failing if "also_fails_on" not in f) if against else None,
            "timings": timings_of([r.get("junit", "") for r in results.values()])}
    data["timing_flags"] = timing_flags(data["timings"], main_checkout() / "logs" / "suite_modal", sha)
    verdict = "PASS" if data["ok"] else "FAIL"
    lines = [f"# Suite on Modal: {sha[:8]} {verdict}", "", f"{subject}", "",
             f"Started {started}; wall time {wall_s / 60:.1f} min ({len(shards)} shards on CPU containers, "
             f"the longest {max((r.get('setup_s', 0) or 0) + (r.get('pytest_s', 0) or 0) for r in results.values()) / 60:.1f} min)."
             if results else f"Started {started}; no shard returned.", "",
             f"**{totals['passed']} passed, {totals['failed']} failed, {totals['errors']} errors, "
             f"{totals['skipped']} skipped** in {len(per_file)} files.", ""]
    if data["timings"]:
        lines += ["Recorded timings: " + "; ".join(f"{k} max {max(v):.0f} s over {len(v)} runs"
                                                  for k, v in data["timings"].items())
                  + (". **Slower than usual:** " + "; ".join(data["timing_flags"]) if data["timing_flags"] else "."), ""]
    if against:
        lines += [f"Against {against['commit'][:8]} ({against['totals']['failed']} failed, {against['totals']['errors']} "
                  f"errors there): {data['new_failures']} of the {len(failing)} failing tests here do not fail there.", ""]
    if (local or {}).get("audit"):
        a = local["audit"]
        lines += [f"App completeness audit of this commit's data service: {a.get('findings')} findings {a.get('counts')} "
                  f"over {a.get('runs_read')} runs; {a.get('file') or a.get('error')}."
                  + (f" Main {a.get('main')}'s app on the same data: {a.get('main_findings')}; new here: "
                     f"{len(a.get('new') or [])}; fixed here: {len(a.get('fixed') or [])}." if "new" in a else ""), ""]
    if outside:
        lines += ["Outside the repository, at their workstation paths: "
                  + "; ".join(f"{o['path']} at {o['commit'][:8]}" for o in outside) + ".", ""]
    if unfinished or missing:
        lines += [f"Shards that did not finish: {unfinished or 'none'}; files no shard reported: {missing or 'none'}.", ""]
    if failing:
        lines += ["## Failing tests", ""]
        for f in failing:
            also = f" (also fails on {f['also_fails_on']})" if f.get("also_fails_on") else (" (NEW)" if against else "")
            lines += [f"### {f['file']}::{f['name']} ({', '.join(f['outcomes'])}){also}", "", "```", f["text"][:8000],
                      "```", ""]
    lines += ["## Per file", "", "| File | Passed | Failed | Errors | Skipped | Seconds |", "|---|---:|---:|---:|---:|---:|"]
    lines += [f"| {k} | {v['passed']} | {v['failed']} | {v['errors']} | {v['skipped']} | {v['seconds']:.1f} |"
              for k, v in data["files"].items()]
    lines += ["", "## Shards", "", "| Shard | rc | Setup s | Pytest s | Planned s | Files |", "|---:|---|---:|---:|---:|---|"]
    lines += [f"| {s['shard']} | {s['rc']} | {s['setup_s']} | {s['pytest_s']} | {s['planned_s']} | {', '.join(s['files'])} |"
              for s in data["shards"]]
    lines += ["", "## Skipped here (pytest's reason)", ""] + [f"- {k} ({n})" for k, n in data["skips"].items()]
    lines += ["", "## Run on the workstation, not on Modal (counted above)", ""]
    lines += [f"- {k}: {v}" for k, v in LOCAL_ONLY.items()]
    lines += ["", "## Skipped by design (not run by this command)", ""] + [f"- {k}: {v}" for k, v in BY_DESIGN.items()]
    return data, "\n".join(lines) + "\n"


def record_durations(logs: Path, sha: str, data: dict) -> None:
    path = logs / "durations.json"
    try:
        rec = json.loads(path.read_text())
    except (OSError, ValueError):
        rec = {"files": {}, "commit": {}}
    for f, v in data["files"].items():
        rec["files"][f] = round(v["seconds"], 1)
        rec["commit"][f] = sha[:8]
    rec["updated"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    path.write_text(json.dumps(rec, indent=1, sort_keys=True) + "\n")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m infra.suite_modal", description=__doc__.split("\n\n")[0])
    ap.add_argument("commit")
    ap.add_argument("--shards", type=int, default=24)
    ap.add_argument("--out", help="default: <main checkout>/logs/suite_modal/<commit>")
    ap.add_argument("--only", nargs="*", default=[], help="run only test files whose path contains one of these")
    ap.add_argument("--strict-audit", action="store_true",
                    help="the page audit fails the suite on any finding (also when logs/suite_modal/AUDIT_STRICT exists)")
    ap.add_argument("--here-only", action="store_true",
                    help="run only the workstation part again and summarize it with the shards' saved results in --out")
    ap.add_argument("--against", help="a commit (its summary under logs/suite_modal/) or a summary.json: marks which "
                                      "failures it shares, e.g. main's")
    args = ap.parse_args(argv)
    sha = _git("rev-parse", "--verify", f"{args.commit}^{{commit}}")
    subject = _git("log", "-1", "--format=%s", sha)
    root = main_checkout()
    logs = root / "logs" / "suite_modal"
    out = Path(args.out) if args.out else logs / (sha[:8] + ("-only" if args.only else ""))
    out.mkdir(parents=True, exist_ok=True)
    logs.mkdir(parents=True, exist_ok=True)
    files = [f for f in test_files(sha) if not args.only or any(x in f for x in args.only)]
    if not files:
        print(f"no test files in {sha[:8]}" + (f" matching {args.only}" if args.only else ""), file=sys.stderr)
        return 2
    if args.here_only:  # the shards as they ran (plan, junit, logs, rc); only the workstation part runs again
        shards = json.loads((out / "shards.json").read_text())
        prior = json.loads((out / "summary.json").read_text())
        for name in ("summary.json", "summary.md"):  # the summary it replaces is kept beside it
            if not (out / f"before-here.{name}").exists():
                (out / f"before-here.{name}").write_text((out / name).read_text())
        started, wall0 = prior["started"], prior["wall_s"]
    else:
        shards = plan(files, load_durations(logs), max(1, args.shards))
        (out / "shards.json").write_text(json.dumps(shards, indent=1) + "\n")
        started, wall0 = time.strftime("%Y-%m-%d %H:%M:%S %z"), 0.0
    t0 = time.time()
    print(f"{sha[:8]} {subject[:90]}\n{len(files)} test files in {len(shards)} shards", flush=True)
    against = None
    if args.against:  # a summary.json, or a commit whose summary is in logs/suite_modal/<commit>/
        path = Path(args.against)
        if not path.is_file():
            path = logs / _git("rev-parse", "--verify", f"{args.against}^{{commit}}")[:8] / "summary.json"
        try:
            against = json.loads(path.read_text())
        except (OSError, ValueError):
            print(f"no summary at {path}: run that commit first", file=sys.stderr)
            return 2
    outside = outside_checkouts(sha)
    results: dict[int, dict] = {}
    if args.here_only:
        for s in prior["shards"]:
            x, lg = out / f"shard-{s['shard']}.xml", out / f"shard-{s['shard']}.log"
            results[s["shard"]] = {k: s.get(k) for k in ("rc", "setup_s", "pytest_s")} | {
                "junit": x.read_text() if x.exists() else "", "log": lg.read_text() if lg.exists() else ""}
    else:
        upload(sha, archive_name(sha))
        for o in outside:
            upload(o["commit"], o["archive"], Path(o["path"]))
        print(f"source uploaded ({time.time() - t0:.0f} s)", flush=True)
    who = getpass.getuser()
    agents_py = named_path(sha, r'^PY = "([^"]+)"', os.environ.get("ARC_PYTHON") or sys.executable)  # arc.agents.PY
    extras = [[o["archive"], o["path"]] for o in outside]
    with (contextlib.nullcontext() if args.here_only else app.run()):
        calls = [(sha, i, s, str(root), agents_py, who, os.getuid(), extras) for i, s in enumerate(shards)]
        for r in ([] if args.here_only else run_shard.starmap(calls, order_outputs=False, return_exceptions=True)):
            if isinstance(r, BaseException):
                print(f"a shard raised: {type(r).__name__}: {str(r)[:300]}", flush=True)
                continue
            results[r["shard"]] = r
            (out / f"shard-{r['shard']}.xml").write_text(r["junit"])
            (out / f"shard-{r['shard']}.log").write_text(r["log"])
            n = parse_junit(r["junit"])
            bad = sum(1 for t in n if {"failed", "error"} & set(t["outcomes"]))
            print(f"[{time.time() - t0:5.0f} s] shard {r['shard']}: rc={r['rc']} {len(n)} tests, {bad} failing, "
                  f"pytest {r['pytest_s']:.0f} s", flush=True)
    for i in range(len(shards)):
        results.setdefault(i, {"rc": "lost", "junit": "", "log": ""})
    if (local := run_local_only(sha, files, out)) is not None:
        print(f"[{time.time() - t0:5.0f} s] here: rc={local['rc']} {len(parse_junit(local['junit']))} workstation-only "
              f"tests, {local['seconds']:.0f} s", flush=True)
    wall = wall0 + time.time() - t0
    data, md = summarize(sha, subject, shards, results, wall, started, outside, against, local)
    audit = data.get("page_audit") or {}
    # strict: fail on a finding main's own app does not also have on the same data (the lead, 20:58); without main's
    # comparison (an error), on any finding
    if (args.strict_audit or (logs / "AUDIT_STRICT").exists()) and (
            audit.get("new") if "new" in audit else audit.get("findings")):
        data["ok"] = False  # the page audit is strict: any finding fails the suite
        data["page_audit_strict"] = True
        md = md.replace(" PASS\n", " FAIL\n", 1) + (
            f"\nFAIL: the page audit is strict: {len(audit['new'])} findings that main {audit.get('main')}'s own app "
            f"does not have: {audit['new'][:20]}\n" if "new" in audit else
            f"\nFAIL: the page audit is strict and found {audit['findings']} gaps.\n")
    (out / "summary.json").write_text(json.dumps(data, indent=1) + "\n")
    (out / "summary.md").write_text(md)
    if not data["unfinished_shards"] and not args.only:
        record_durations(logs, sha, data)
    t = data["totals"]
    print(f"{'PASS' if data['ok'] else 'FAIL'} {sha[:8]}: {t['passed']} passed, {t['failed']} failed, {t['errors']} "
          f"errors, {t['skipped']} skipped; wall {wall / 60:.1f} min; {out / 'summary.md'}", flush=True)
    return 0 if data["ok"] else (2 if data["unfinished_shards"] or data["files_not_reported"] else 1)


if __name__ == "__main__":
    sys.exit(main())
