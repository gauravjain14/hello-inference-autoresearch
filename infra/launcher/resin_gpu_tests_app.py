"""Modal app for infra/launcher/resin_gpu_tests.py: Resin's GPU tests (the model tests in models/cuda/tests and the
runtime's in tests/) on the product image (resin_app's), with the tested worktree's Resin sources and tests.
Environment, read at import (the CLI sets it): ARC_RESIN_SRC (the worktree), ARC_JOB_APP, ARC_JOB_GPU,
ARC_JOB_TIMEOUT."""
from __future__ import annotations

import os
import signal
import subprocess
import time

import modal

from infra.launcher import resin_app

TESTS = f"{resin_app.LIVE}/resin_tests"
image = (resin_app.image
         .add_local_dir(resin_app.RESIN / "models" / "cuda" / "tests", f"{TESTS}/models/cuda/tests",
                        ignore=["**/__pycache__", "**/*.py[co]"])
         .add_local_dir(resin_app.RESIN / "tests", f"{TESTS}/tests", ignore=["**/__pycache__", "**/*.py[co]"])
         .add_local_file(resin_app.RESIN / "conftest.py", f"{TESTS}/conftest.py"))
app = modal.App(os.environ.get("ARC_JOB_APP", "neon-arc-resin-gpu-tests"))


RESULT = ("PASSED", "FAILED", "ERROR", "SKIPPED")  # pytest -rA's result lines


def run_files(argv, paths: list[str], cwd: str, file_s: float, budget_s: float) -> dict:
    """pytest each file in its own process (`argv(i)` + the file), its process group killed after `file_s`, so one
    hung test costs its file's timeout and not the job's. A file is started only if its timeout still fits in
    `budget_s`; the others are listed in `not_run`. pytest-timeout is not in the image, hence the process per file."""
    t0, lines, tails, rcs, timed_out, not_run = time.monotonic(), [], [], [], [], []
    for i, path in enumerate(paths):
        if time.monotonic() - t0 + file_s > budget_s:
            not_run = paths[i:]
            break
        p = subprocess.Popen([*argv(i), f"{cwd}/{path}"], cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                             text=True, start_new_session=True)
        try:
            out, _ = p.communicate(timeout=file_s)
        except subprocess.TimeoutExpired:
            os.killpg(p.pid, signal.SIGKILL)  # pytest and anything it started
            out, _ = p.communicate()
            timed_out.append(path)
        rcs.append(p.returncode)
        lines += [ln for ln in out.splitlines() if ln.startswith(RESULT)]
        if path in timed_out:
            lines.append(f"ERROR {path} - timed out after {file_s:.0f} s: its process group was killed")
        tails.append(f"=== {path} (rc {p.returncode}) ===\n{out[-4000:]}")
    n = {k: sum(1 for ln in lines if ln.startswith(k)) for k in ("PASSED", "FAILED", "ERROR")}
    skipped = sum(int(ln.split("[", 1)[1].split("]", 1)[0]) for ln in lines if ln.startswith("SKIPPED ["))
    last = ", ".join([f"{n['PASSED']} passed"] + [x for x in (f"{skipped} skipped" * bool(skipped),
                                                               f"{n['FAILED']} failed" * bool(n["FAILED"]),
                                                               f"{n['ERROR']} error" * bool(n["ERROR"])) if x])
    last += "".join(x for x in (f"; {len(timed_out)} file timed out" * bool(timed_out),
                                f"; {len(not_run)} files not run" * bool(not_run)))
    return {"rc": 0 if rcs and not any(rcs) and not timed_out and not not_run else 1, "results": lines,
            "last": [f"{last} in {time.monotonic() - t0:.1f}s"], "timed_out": timed_out, "not_run": not_run,
            "tail": "\n".join(tails)[-30000:]}


@app.function(image=image, gpu=resin_app.GPU, cpu=8.0, memory=65536, timeout=resin_app.TIMEOUT,
              volumes=resin_app.VOLUMES)
def pytest_gpu(paths: list[str], selector: str = "", file_s: int = 0, budget_s: int = 0) -> dict:
    """pytest `paths` (relative to engine/resin) with a fresh, unique --basetemp and keep-all retention. With `file_s`,
    each file runs in its own process, killed after `file_s` (run_files), within `budget_s`."""
    from deploy.jit_cache import ensure_kernel_cache_dirs, scope_host_object_caches

    scope_host_object_caches(resin_app.KERNEL_MOUNT)
    ensure_kernel_cache_dirs()
    tag = os.urandom(6).hex()

    def argv(i: int | None = None) -> list[str]:  # each process its own --basetemp: pytest clears an existing one
        return [resin_app.VENV_PY, "-m", "pytest", "-q", "-rA", "-p", "no:cacheprovider", f"--rootdir={TESTS}",
                f"--basetemp=/tmp/pytest-arc-{tag}" + (f"-{i}" if i is not None else ""), "-o",
                "tmp_path_retention_count=1000000000", "-o", "tmp_path_retention_policy=all",
                *(["-k", selector] if selector else [])]
    name = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True,
                          text=True).stdout.strip()
    # the tests' own records (ARC_OPTEST_REPORT, one JSON line per case): returned whole, so no record is lost to the
    # output's tail
    report = os.environ.setdefault("ARC_OPTEST_REPORT", f"/tmp/optest-{tag}.jsonl")
    t = time.time()
    if file_s:
        res = run_files(argv, paths, TESTS, file_s, budget_s or resin_app.TIMEOUT - 180)
        resin_app.kernel_volume.commit()
        return {**res, "gpu": name, "seconds": round(time.time() - t, 1), "file_s": file_s,
                "report": _report(report)}
    proc = subprocess.run([*argv(), *[f"{TESTS}/{p}" for p in paths]], capture_output=True, text=True, cwd=TESTS)
    resin_app.kernel_volume.commit()
    lines = proc.stdout.strip().splitlines()
    return {"rc": proc.returncode, "gpu": name, "seconds": round(time.time() - t, 1),
            "results": [ln for ln in lines if ln.startswith(RESULT)],
            "last": lines[-1:], "tail": (proc.stdout + "\n--- stderr ---\n" + proc.stderr)[-30000:],
            "report": _report(report)}


def _report(path: str, limit: int = 20000) -> list:
    """The ARC_OPTEST_REPORT records the tests wrote (at most `limit`); [] when there are none."""
    import json
    try:
        rows = [ln for ln in open(path).read().splitlines() if ln.strip()]
    except OSError:
        return []
    out = []
    for ln in rows[:limit]:
        try:
            out.append(json.loads(ln))
        except ValueError:
            out.append({"unparsed": ln[:500]})
    return out


# without resin/: the tests import the image's built package, not the uncompiled source
cpu_image = resin_app.image.add_local_dir(resin_app.RESIN, f"{TESTS}/engine_resin",
                                          ignore=["**/__pycache__", "**/*.py[co]", "target/**", "resin/**"])


@app.function(image=cpu_image, cpu=4.0, memory=32768, timeout=1800)
def pytest_cpu(paths: list[str], selector: str = "") -> dict:
    """CPU: pytest `paths` of engine/resin with the image's compiled modules (no GPU, no lease)."""
    root = f"{TESTS}/engine_resin"
    argv = [resin_app.VENV_PY, "-m", "pytest", "-q", "-rA", "-p", "no:cacheprovider",
            f"--basetemp=/tmp/pytest-arc-{os.urandom(6).hex()}", "-o", "tmp_path_retention_count=1000000000", "-o",
            "tmp_path_retention_policy=all", *paths] + (["-k", selector] if selector else [])
    proc = subprocess.run(argv, capture_output=True, text=True, cwd=root)
    lines = proc.stdout.strip().splitlines()
    return {"rc": proc.returncode, "results": [ln for ln in lines if ln.startswith(("PASSED", "FAILED", "ERROR", "SKIPPED"))],
            "last": lines[-1:], "tail": (proc.stdout + "\n--- stderr ---\n" + proc.stderr)[-12000:]}


@app.function(image=cpu_image, cpu=8.0, memory=32768, timeout=3600)
def cargo_test(crates: list[str], selector: str = "") -> dict:
    """CPU: `cargo test --locked -p <crate>...`, every target (library and integration tests), in the Resin sources
    the image was built from (the tested worktree's crates; building the image compiled them all)."""
    argv = ["cargo", "test", "--locked", *[x for c in crates for x in ("-p", c)], *([selector] if selector else [])]
    t = time.time()
    proc = subprocess.run(argv, capture_output=True, text=True, cwd=resin_app.SRC,
                          env={**os.environ, "CARGO_TARGET_DIR": "/tmp/cargo-target"})
    lines = (proc.stdout + proc.stderr).strip().splitlines()
    return {"rc": proc.returncode, "seconds": round(time.time() - t, 1),
            "results": [ln for ln in lines if ln.startswith("test ") or ln.startswith("test result:")],
            "last": lines[-1:], "tail": (proc.stdout + "\n--- stderr ---\n" + proc.stderr)[-20000:]}
