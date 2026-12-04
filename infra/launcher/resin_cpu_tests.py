"""CPU-only Modal job (app `arc-resin-cpu-tests`): build a worktree's Resin, run its Rust unit tests, install the
Python package and run Python tests, all without a GPU or the CUDA image. For serving-layer changes (HTTP server,
telemetry, scheduler) that Rust and CPU tests cover. Like lane M's `lane_m_rust.py`, the sources are mounted live and
cargo's home and target dir persist on a volume (`arc-resin-cpu-cargo`), so a rerun compiles only what changed.

  ARC_RESIN_SRC=<worktree> modal run infra/launcher/resin_cpu_tests.py \\
      --cargo "-p resin-py --lib telemetry" --pytest "tests/runtime/test_http_telemetry.py"

`--cargo` takes one or more `cargo test` argument lists separated by `;`. `--pytest` paths are relative to
engine/resin. An empty `--cargo` or `--pytest` skips that part.
"""
from __future__ import annotations

import json
import os
import re
import shlex
import shutil
import subprocess
import time
from pathlib import Path

import modal

# inside the container this file is /root/resin_cpu_tests.py, with no checkout above it (the image already holds the source)
_up = Path(__file__).resolve().parents
ROOT = Path(os.environ.get("ARC_RESIN_SRC") or (_up[2] if len(_up) > 2 else "/"))
RESIN = ROOT / "engine" / "resin"
SRC = "/src"
PATH = "/root/.cargo/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"

app = modal.App("arc-resin-cpu-tests")
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("curl", "build-essential", "pkg-config", "git")
    .run_commands("curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal")
    .env({"PATH": PATH})
    .pip_install("torch", index_url="https://download.pytorch.org/whl/cpu")
    .pip_install("maturin>=1.9,<2", "numpy", "blake3", "pytest==8.4.2", "hypothesis", "tokenizers", "jsonschema")
    # the engine's dev group (engine/resin/pyproject.toml) and the model packages' own dependencies, so the tests that
    # need them run here instead of failing at import (the 2026-12-04 baseline: 28 errors were missing packages);
    # uv_build is the model packages' build backend (models/*/pyproject.toml), for their editable install
    .pip_install("uv_build>=0.9.2,<0.10", "hypothesis>=6.140,<7", "tml-renderers==0.2.0", "huggingface-hub>=0.35", "safetensors>=0.5",
                 "renderers==0.1.9", "tokenizers>=0.22.2", "transformers>=5.14.1", "deepseek-recipe==0.2.0",
                 "openai-harmony==0.0.8", "matplotlib>=3.10,<4", "pillow>=10", "httpx", "ty>=0.0.90")
    # models/ is part of the engine's tests (resin_models_torch, resin_models_cuda): 38 of the baseline's failures
    # were its absence. The build's tree key leaves it out (_tree_key): it is Python, built by nothing here.
    .add_local_dir(RESIN, f"{SRC}/engine/resin", ignore=["**/target/**", "**/__pycache__", "**/*.py[co]"])
    .add_local_dir(ROOT / "docs", f"{SRC}/docs", ignore=["img/**"])
)
cargo_volume = modal.Volume.from_name("arc-resin-cpu-cargo", create_if_missing=True, version=2)


def _run(argv: list[str], cwd: str, env: dict) -> tuple[int, str]:
    proc = subprocess.run(argv, cwd=cwd, env=env, capture_output=True, text=True)
    return proc.returncode, proc.stdout + "\n--- stderr ---\n" + proc.stderr


def _tree_key(root: str) -> str:
    """sha256 of every file's relative path and content under `root` (the mounted engine sources), first 16 hex.
    models/ is left out: it is Python the cargo build never reads, so a change there keeps the same build dir."""
    import hashlib
    h = hashlib.sha256()
    for path in sorted(Path(root).rglob("*")):
        if path.is_file() and path.relative_to(root).parts[0] != "models":
            h.update(str(path.relative_to(root)).encode() + b"\0")
            h.update(path.read_bytes())
    return h.hexdigest()[:16]


@app.function(image=image, cpu=16, memory=32768, timeout=3600, volumes={"/cache": cargo_volume})
def build_and_test(cargo: str = "", pytest: str = "", python: str = "") -> dict:
    """`cargo test <cargo>`, then (if `pytest` or `python`) install the package and run pytest / a Python snippet."""
    # Cargo writes next to the sources (Cargo.lock checks): work on a copy, not the read-only mount.
    work = "/work"
    shutil.copytree(SRC, work, dirs_exist_ok=True)
    engine = f"{work}/engine/resin"
    # One target dir per source content: every worktree copies to the same /work path, and cargo trusts mtimes, so a
    # shared target dir let one tree's build stand in for another's whose files were older (tonight: main's
    # prefix-cache tests ran against a lane's freshly built resin-core). The same tree reuses its own build.
    tree = _tree_key(engine)
    env = {**os.environ, "CARGO_HOME": "/cache/cargo-home", "CARGO_TARGET_DIR": f"/cache/target/{tree}",
           "CARGO_TERM_COLOR": "never", "RUSTUP_HOME": "/root/.rustup", "PYO3_PYTHON": shutil.which("python3")}
    os.makedirs("/cache/cargo-home", exist_ok=True)
    out: dict = {"tree": tree}
    for index, args in enumerate(part for part in cargo.split(";") if part.strip()):
        t = time.time()
        rc, log = _run(["cargo", "test", "--locked", *shlex.split(args)], engine, env)
        out[f"cargo{index}"] = {
            "args": args, "rc": rc, "seconds": round(time.time() - t, 1),
            "summary": [ln for ln in log.splitlines()
                        if ln.startswith(("test result:", "error", "test ", "request,", "step:")) or "panicked" in ln][:300],
            "tail": log[-15000:]}
    if pytest or python:
        t = time.time()
        # Editable: the compiled module lands in the source tree, which the tests import (their conftest puts
        # engine/resin first on sys.path).
        rc, log = _run(["python", "-m", "pip", "install", "--no-deps", "--no-build-isolation", "-q", "-e", ".",
                        "-e", "models/torch", "-e", "models/cuda"], engine, env)
        out["install"] = {"rc": rc, "seconds": round(time.time() - t, 1), "tail": log[-6000:]}
        if rc == 0 and pytest:
            t = time.time()
            # every failure keeps its error line: a wide terminal for the short summary's reasons, and --tb=line
            # (one "file:line: Error: message" per failure); collection errors keep their "E " lines
            rc, log = _run(["python", "-m", "pytest", "-q", "-rA", "--tb=line", "-p", "no:cacheprovider",
                            *shlex.split(pytest)], engine, {**env, "COLUMNS": "400"})
            lines = log.splitlines()
            out["pytest"] = {"rc": rc, "seconds": round(time.time() - t, 1),
                             "results": [ln for ln in lines if ln.startswith(("PASSED", "FAILED", "ERROR", "SKIPPED"))],
                             "errors": [ln for ln in lines if ln.startswith("E ") or re.match(r"^/?\S+\.py:\d+: \S", ln)
                                        or ln.startswith("_") and (" ERROR " in ln or " FAIL" in ln)][:4000],
                             "tail": log[-15000:]}
        if rc == 0 and python:
            rc, log = _run(["python", "-c", python], engine, env)
            out["python"] = {"rc": rc, "tail": log[-15000:]}
    cargo_volume.commit()
    return out


@app.local_entrypoint()
def main(cargo: str = "", pytest: str = "", python: str = "", out: str = "") -> None:
    result = build_and_test.remote(cargo, pytest, python)
    text = json.dumps(result, indent=1)
    if out:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        Path(out).write_text(text)
    print(f"== tree {result.pop('tree', None)} (CARGO_TARGET_DIR /cache/target/<tree>)")
    for part, value in result.items():
        print(f"== {part}: rc={value.get('rc')} seconds={value.get('seconds')}")
        for line in value.get("summary", value.get("results", [])):
            print("  ", line)
        if value.get("rc"):
            print(value.get("tail", "")[-6000:])
