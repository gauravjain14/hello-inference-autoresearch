"""The data-only task layer: kar's driver serves a task's data from JSON and never imports or compiles the task's code.

kar's driver reads a task's Python in these places (kar 0.3.0), all through kar.task.spec.Task.attr:
  - shape lists: Task.shape_list (shapes.py) for the runner's time limits, init, the board, the plan checks, the
    profile rows and the floors;
  - the op model: kar.sol.gap.floors calls the bytes and flops functions (opmodel.py) per shape, for the floors, the
    gap tables, the profile pages and every speed-of-light figure;
  - a task-defined score (Runner.ab, Runner.gap, Run.score_fn) and a judge's output parser (judge.py): functions of
    data kar measures during the run, which no table can hold. A task that names one is refused here.
And kar's lint parses each candidate's source (ast.parse with the file's name). That compiles nothing, but a compile
audit hook such as arc/kar_guard.py's sees it as a compile of author code.
Everything that runs task or candidate code (the reference, the inputs, the baseline, the canaries, every candidate)
already runs in kar's job worker, a GPU job through arc-spool.

This layer:
  1. evaluate(): the task-metadata job (task_meta.py) runs in a narrower view (arc/sandbox_nest.py; everything
     read-only, kar's run and the model-API socket's folder hidden), evaluates the shape lists and the op model on
     every shape, and prints JSON;
  2. validate(): the JSON is data of a fixed shape and size, or it is refused;
  3. compare_recorded()/record(): RUN/task_meta.json keeps the data a run was made with (and its sha256). A later
     driver on the same run refuses data that differs from it, or a record that does not match its own hash;
  4. install(): Task.attr serves only that data and refuses everything else, Task.activate puts no task folder on
     sys.path, and kar's lint parses source as data under a neutral name. It first checks that kar is the one this
     inventory was made of (its version and the sha256 of every file listed in KAR_PINNED), and refuses any other:
     another kar may read task code where these patches do not reach.
A task whose own Python decides more than its shapes and op model (a score, a judge's output parser) is refused
before anything runs (allowed_refs), and the data may hold exactly those refs (check_refs).
"""
from __future__ import annotations

import ast
import copy
import json
import math
import os
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from arc.kar_spool import spool

TASK_META = Path(__file__).resolve().parent / "task_meta.py"
MODEL_SOCKET = "/run/arc/model.sock"   # arc/sandbox.py's MODEL_SOCKET: where the driver's sandbox binds the model proxy
RECORD = "task_meta.json"
MAX_JSON_BYTES = 4 << 20              # either stream of the metadata job; past it the job is stopped
STDERR_TAIL = 1500                    # what of the job's stderr a refusal quotes
MAX_ITEMS = 10000
KAR_VERSION = "0.3.0"
# sha256 of every kar file this layer depends on: spec.py (Task.attr, Task.activate), lint.py (its module-level `ast`)
# and every driver-side caller of Task.attr in the inventory above
KAR_PINNED = {
    "task/spec.py": "65716c8799bb21ffc3058e829dac67dcff8680914cb03f69597b4f1052e7a24a",
    "evaluate/lint.py": "33cbfb95acefcc61e665ca752d3f63be6033acd70317d24036656feacc92ccaa",
    "runner.py": "39dfc65ce5bf99022303dc0615194b52b245fb54ab3a4a01488086613ffa69d2",
    "checks.py": "8e1c92bf58bf01095d39ead6c28a4852c7c30b970d73510e47b05d94a14567be",
    "sol/gap.py": "72f8d12491da0368fb32cbe2513a06ac68c8791d69cb151abfaa65899236f6b2",
    "run/records.py": "5cf20c3916a22132cf6cb6db926de47728c3eae0ea698571a53f610705b53645",
    "run/roles.py": "c1c64222fbd4f71e0ee8b0353b91448c4601270c91c66e9df728f2af5ef069ae",
    "run/session.py": "0464164cf891fe90a1144f7c231cb75d0c35f8aeb1a9ac8805e58cb020928ddf",
    "judge.py": "8e2857732633ac3ddca57a9f9b97305a527623836ab18b3f579b547f11849a02",
}
SHAPE_KEYS = {"args", "name", "weight"}   # what kar reads of a shape (kar.task.spec.Task.shape_list)
REGISTRY: dict[str, dict] = {}     # a task folder's realpath -> its data


class DataOnlyRefused(Exception):
    """The task's data is missing, malformed, changed, or the driver asked for task code."""


def evaluate(task_dir, hidden: list, nest: str, kar_repo: str, timeout_s: float = 300,
             model_socket: str | None = MODEL_SOCKET) -> dict:
    """Run the task-metadata job in a narrower view (`hidden` folders hidden) and return its validated JSON. The
    model-API socket's folder is hidden too: a read-only view does not stop connect() on a Unix socket. orchestrate
    passes the kar run folder in `hidden` once it exists; at init the job sees the rest of the driver's view
    read-only (the lane's clone included), which holds nothing secret and nothing it could write."""
    task_dir = str(Path(task_dir).resolve())
    if model_socket and os.path.isdir(os.path.dirname(model_socket)):
        hidden = [*hidden, os.path.dirname(model_socket)]
    argv = [sys.executable, "-I", nest, "--ro", task_dir, "--ro", str(TASK_META.parent), "--ro", kar_repo,
            *[x for h in hidden for x in ("--hide", str(h))], "--chdir", task_dir, "--",
            sys.executable, "-I", str(TASK_META), kar_repo, task_dir]
    # both streams go to unnamed files, never into this process's memory beyond MAX_JSON_BYTES: past that on either,
    # the job is stopped and refused
    with tempfile.TemporaryFile() as out, tempfile.TemporaryFile() as err:
        p = subprocess.Popen(argv, stdout=out, stderr=err, stdin=subprocess.DEVNULL, start_new_session=True)
        deadline, why = time.time() + timeout_s, None
        while p.poll() is None:
            if max(os.fstat(out.fileno()).st_size, os.fstat(err.fileno()).st_size) > MAX_JSON_BYTES:
                why = f"printed more than {MAX_JSON_BYTES} bytes"
            elif time.time() > deadline:
                why = f"ran over {timeout_s:.0f} s"
            if why:
                os.killpg(p.pid, signal.SIGKILL)
                p.wait()
                break
            time.sleep(0.05)
        err.seek(max(0, os.fstat(err.fileno()).st_size - STDERR_TAIL))
        tail = err.read(STDERR_TAIL).decode(errors="replace")
        if why or p.returncode != 0 or os.fstat(out.fileno()).st_size > MAX_JSON_BYTES:
            raise DataOnlyRefused(f"the task-metadata job {why or f'failed (exit {p.returncode})'}: {tail}")
        out.seek(0)
        data = out.read(MAX_JSON_BYTES)
    try:
        meta = json.loads(data)
    except (ValueError, RecursionError) as e:          # RecursionError: nesting deeper than the parser goes
        raise DataOnlyRefused(f"the task-metadata job printed no JSON ({e})") from None
    validate(meta)
    return meta


def _scalar(v) -> bool:
    return isinstance(v, (str, bool)) or v is None or (isinstance(v, (int, float)) and math.isfinite(v))


def _number(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def validate(meta) -> None:
    """Raise DataOnlyRefused unless `meta` is task data of the fixed shape task_meta.py writes."""
    def need(ok, why):
        if not ok:
            raise DataOnlyRefused(f"task data: {why}")
    need(isinstance(meta, dict) and set(meta) == {"task_sha", "values", "calls"}, "not {task_sha, values, calls}")
    need(isinstance(meta["task_sha"], str) and len(meta["task_sha"]) == 64, "task_sha is not a sha256")
    need(isinstance(meta["values"], dict) and isinstance(meta["calls"], dict), "values and calls are not objects")
    for ref, items in meta["values"].items():
        need(isinstance(ref, str) and isinstance(items, list) and len(items) <= MAX_ITEMS, f"{ref}: not a list")
        for s in items:
            need(isinstance(s, dict) and isinstance(s.get("args"), dict) and set(s) <= SHAPE_KEYS,
                 f"{ref}: a shape is not {{args, name, weight}}")
            need(all(_scalar(v) for v in s["args"].values()) and _scalar(s.get("name"))
                 and (s.get("weight") is None or _number(s["weight"])), f"{ref}: a shape holds more than plain data")
    for ref, calls in meta["calls"].items():
        need(isinstance(ref, str) and isinstance(calls, list) and len(calls) <= MAX_ITEMS, f"{ref}: not a list")
        for c in calls:
            need(isinstance(c, dict) and set(c) == {"args", "value"} and isinstance(c["args"], dict)
                 and all(_scalar(v) for v in c["args"].values()), f"{ref}: a call is not {{args, value}}")
            v = c["value"]
            need(_number(v) or (isinstance(v, dict) and all(isinstance(k, str) and _number(x) for k, x in v.items())),
                 f"{ref}: a value is not a number or a {{name: number}} object")


def compare_recorded(run_dir, meta) -> None:
    """Refuse when the run was made with other task data, or its record does not match its own hash."""
    p = Path(run_dir) / RECORD
    if not p.exists():
        return
    try:
        rec = json.loads(p.read_text())
        ok = spool.sha256(spool.canonical(rec["meta"]).encode()) == rec["meta_sha256"]
    except (ValueError, KeyError, TypeError):
        ok = False
    if not ok:
        raise DataOnlyRefused(f"{p} does not match its own hash: it was changed after it was written")
    if rec["meta_sha256"] != spool.sha256(spool.canonical(meta).encode()):
        raise DataOnlyRefused(f"the task's data differs from what {p} recorded when the run was made")


def record(run_dir, meta) -> None:
    p = Path(run_dir) / RECORD
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name("." + RECORD + ".tmp")
    tmp.write_text(json.dumps({"meta_sha256": spool.sha256(spool.canonical(meta).encode()), "meta": meta}, indent=1))
    os.replace(tmp, p)


def register(task_dir, meta) -> None:
    REGISTRY[os.path.realpath(task_dir)] = meta


def served_attr(self, ref):
    """kar's Task.attr, served from the task's data: shape lists, and the op model as a lookup by shape."""
    meta = REGISTRY.get(os.path.realpath(self.root))
    if meta is None:
        raise DataOnlyRefused(f"{self.root}: no task data; in the data-only layer kar's driver imports no task code")
    if ref in meta["values"]:
        return copy.deepcopy(meta["values"][ref])
    if ref in meta["calls"]:
        table = meta["calls"][ref]

        def lookup(**args):
            for c in table:
                if c["args"] == args:
                    return copy.deepcopy(c["value"])
            raise DataOnlyRefused(f"{ref} was not evaluated on {args}")
        return lookup
    raise DataOnlyRefused(f"{ref} is task code: in the data-only layer it runs only in kar's job worker")


def no_task_imports(self):
    """kar's Task.activate: puts the task folder on sys.path; in the data-only layer nothing is imported from it."""


class ParseOnly:
    """kar's lint's `ast` module, with parse() reading source as data under a neutral file name. ast.parse compiles
    nothing, but under the candidate's own name a compile audit hook (arc/kar_guard.py) cannot tell it from code."""

    def __getattr__(self, name):
        return getattr(ast, name)

    @staticmethod
    def parse(source, filename="<unknown>", *args, **kwargs):
        return ast.parse(source, "<kar lint>", *args, **kwargs)


def check_kar(kar_dir, version: str) -> None:
    """Refuse a kar other than the one this layer's inventory was made of."""
    bad = [rel for rel, digest in KAR_PINNED.items()
           if not (Path(kar_dir) / rel).is_file() or spool.sha256((Path(kar_dir) / rel).read_bytes()) != digest]
    if version != KAR_VERSION or bad:
        raise DataOnlyRefused(f"kar {version} at {kar_dir} is not the kar {KAR_VERSION} this layer was checked against"
                              + (f" ({', '.join(bad)} differ)" if bad else "") + ": redo the inventory first")


def allowed_refs(task) -> tuple[set, set]:
    """(the shape-list refs, the op-model refs) kar's driver may be served for `task`. A task-defined score or judge
    output parser is a function of what kar measures during the run, so no table can hold it: such a task is
    refused, before anything of it runs."""
    for ref, what in ((task.score, "score"), ((task.judge or {}).get("parse"), "judge output parser")):
        if ref:
            raise DataOnlyRefused(f"{ref}: the task defines its own {what}, which is task code the driver would run")
    return ({r for r in (task.shapes, task.nearby) if r},
            {r for r in (task.opmodel.get("bytes"), task.opmodel.get("flops")) if r})


def check_refs(meta, task) -> None:
    """The data holds exactly the task's shape lists and op model, nothing else."""
    values, calls = allowed_refs(task)
    if set(meta["values"]) != values or set(meta["calls"]) != calls:
        raise DataOnlyRefused(f"the task data holds {sorted(meta['values'])} and {sorted(meta['calls'])}, not the "
                              f"task's shape lists {sorted(values)} and op model {sorted(calls)}")


def install() -> None:
    """Serve kar's task lookups from REGISTRY (once per process), on the kar this layer was checked against."""
    import kar
    from kar.evaluate import lint
    from kar.task import spec
    if spec.Task.attr is served_attr:
        return
    check_kar(Path(kar.__file__).parent, getattr(kar, "__version__", "unknown"))
    spec.Task.attr, spec.Task.activate = served_attr, no_task_imports
    lint.ast = ParseOnly()
