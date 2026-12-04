"""A Modal app module is imported twice: here, with this machine's settings, and again inside the container, which has none of
them. A real start on 4 GPUs counted 1 GPU (2026-12-03 05:20), and the time limit read as one hour whatever was asked for.
CPU only, starts nothing.

    /home/gaurav/anaconda3/bin/python -m pytest -q arc/tests/test_container_settings.py
"""
from __future__ import annotations

import ast
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
APPS = sorted((ROOT / "infra" / "launcher").glob("*_app.py"))


def _read(module: str, env: dict, names: list[str]) -> list:
    code = (f"import sys, json; sys.path.insert(0, {str(ROOT)!r}); from infra.launcher import {module} as M; "
            f"print(json.dumps([getattr(M, n) for n in {names!r}]))")
    base = {k: v for k, v in os.environ.items() if not k.startswith(("ARC_JOB_", "ARC_REF_"))}
    out = subprocess.run([sys.executable, "-c", code], env={**base, **env}, capture_output=True, text=True, check=True, cwd=ROOT)
    return json.loads(out.stdout.splitlines()[-1])


@pytest.mark.parametrize("gpus", [1, 2, 4])
@pytest.mark.parametrize("module", ["resin_app", "vllm_app"])
def test_a_job_that_rents_n_gpus_reads_n_inside_the_container(module, gpus):
    asked = {"ARC_JOB_GPU": f"H200:{gpus}", "ARC_JOB_TIMEOUT": "7210", "ARC_JOB_FAMILY": "deepseek_v41"}
    ngpu, limit, given = _read(module, asked, ["NGPU", "TIMEOUT", "CONTAINER_ENV"])
    assert (ngpu, limit) == (gpus, 7210)
    assert _read(module, given, ["NGPU", "TIMEOUT"]) == [gpus, 7210]  # only what the container is given
    if gpus > 1:
        assert _read(module, {}, ["NGPU"]) == [1]  # and without it, this is what it read


def _module_settings(tree: ast.Module) -> set[str]:
    """Module names that come from this machine's ARC_ settings, directly or through another such name."""
    got: set[str] = set()
    for _ in range(4):
        for n in tree.body:
            if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name):
                text = ast.unparse(n.value)
                names = {x.id for x in ast.walk(n.value) if isinstance(x, ast.Name)}
                if "os.environ" in text and "ARC_" in text or names & got:
                    got.add(n.targets[0].id)
    return got


def _given(tree: ast.Module, fn: ast.FunctionDef) -> set[str]:
    """The settings the function's container is given: env=CONTAINER_ENV, directly or through a shared keyword dict."""
    src = {n.targets[0].id: n.value for n in tree.body if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name)}
    out: set[str] = set()
    for d in fn.decorator_list:
        kws = list(d.keywords) if isinstance(d, ast.Call) else []
        for k in list(kws):
            if k.arg is None and isinstance(k.value, ast.Name) and isinstance(src.get(k.value.id), ast.Call):
                kws += src[k.value.id].keywords
        for k in kws:
            if k.arg == "env" and isinstance(k.value, ast.Name) and isinstance(src.get(k.value.id), ast.Dict):
                out |= {x.value for x in src[k.value.id].keys if isinstance(x, ast.Constant)}
    return out


def _needs(tree: ast.Module, fn: ast.FunctionDef) -> set[str]:
    """The ARC_ settings behind the module names this function's code uses, helpers of the module it calls included."""
    funcs = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
    src = {n.targets[0].id: n.value for n in tree.body if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name)}
    seen, todo, used = set(), [fn], set()
    while todo:
        f = todo.pop()
        if f.name in seen:
            continue
        seen.add(f.name)
        for b in f.body:
            for x in ast.walk(b):
                if isinstance(x, ast.Name):
                    used.add(x.id)
                    if x.id in funcs:
                        todo.append(funcs[x.id])
    names, env = used & _module_settings(tree), set()
    work = list(names)
    done: set[str] = set()
    while work:
        n = work.pop()
        if n in done or n not in src:
            continue
        done.add(n)
        for x in ast.walk(src[n]):
            if isinstance(x, ast.Constant) and isinstance(x.value, str) and x.value.startswith("ARC_"):
                env.add(x.value)
            if isinstance(x, ast.Name):
                work.append(x.id)
    return env


# only used while the image is put together here, or only the app's own name: nothing the container's code depends on
LOCAL_ONLY = {"ARC_JOB_APP", "ARC_RESIN_SRC", "ARC_REF_IMAGE", "ARC_HF_SECRET", "ARC_RELEASE_CONF", "ARC_RELEASE_FILE"}


@pytest.mark.parametrize("path", APPS, ids=lambda p: p.name)
def test_every_setting_a_container_function_uses_is_given_to_its_container(path):
    tree = ast.parse(path.read_text())
    for fn in (n for n in tree.body if isinstance(n, ast.FunctionDef)):
        if not any("app.function" in ast.unparse(d) for d in fn.decorator_list):
            continue
        missing = _needs(tree, fn) - _given(tree, fn) - LOCAL_ONLY
        assert not missing, f"{path.name} {fn.name}() uses {sorted(missing)} inside the container, which does not have it"


def test_the_search_would_have_caught_the_real_bug():
    src = (ROOT / "infra" / "launcher" / "resin_app.py").read_text().replace(", env=CONTAINER_ENV)", ")")
    tree = ast.parse(src)
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "resin")
    assert {"ARC_JOB_GPU", "ARC_JOB_TIMEOUT"} <= _needs(tree, fn) - _given(tree, fn)
