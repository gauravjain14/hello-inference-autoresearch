"""`launch.py orchestrate`: one kar request from the orchestrator, run in kar's driver sandbox.

    python -I $ARC_HOME/arc/kar_spool/launch.py orchestrate --task TASK --run RUN --cmd init|run|gap|profile|eval
                                                            --minutes M [--agent claude | --agent-cmd T]
                                                            [--lanes N] [--data-only]

  1. The task's provenance (provenance.py), before anything imports it: kar's read-only checkout, or a task the
     orchestrator signed. The task's files are hashed again right before kar loads them. With --data-only (off by
     default), the driver then imports none of the task's code: a sandboxed job evaluates the task's data, which kar
     is served from (data_only.py), bound to the task files kar freezes and to the data the run was made with.
  2. GPU jobs go through arc-spool on the run's GPU type ($ARC_HOME/runs/$ARC_RUN/spec.json).
  3. --cmd:
       init                 create the kar run RUN from the task: the evaluator's proof, calibration, the baseline's
                            profile
       run                  init, then a team of --lanes agents (--agent) on it until the run stops or time is up
       gap, profile, eval   kar's own command on the task's baseline, with RUN as its output folder
  4. RUN/result.json, with what there is of: status, cmd, reason, best (candidate id), candidate (its kernel.py), and
     over the scored shapes (weighted means) ref_us (the baseline), best_us, floor_us, plus speedup (kar's measured
     score against the baseline) and sol (the best's fraction of speed of light).
Exit 0 when the command succeeded. The orchestrator also stops the driver when the minutes run out; this stops kar
STOP_MARGIN_S earlier, the way `kar stop` does (SIGTERM), so result.json is still written.
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import sys
import threading
from pathlib import Path

from arc.kar_spool import data_only, install, mode, provenance, split, spool, verdict

CMDS = ("init", "run", "gap", "profile", "eval")
STOP_MARGIN_S = 30


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="launch.py orchestrate")
    p.add_argument("--task", required=True)
    p.add_argument("--run", required=True)
    p.add_argument("--cmd", required=True, choices=CMDS)
    p.add_argument("--minutes", required=True, type=float)
    p.add_argument("--agent", default="claude")
    p.add_argument("--agent-cmd", help="kar's own agent command template, instead of the --agent preset")
    p.add_argument("--lanes", type=int, default=1)
    p.add_argument("--data-only", action="store_true",
                   help="serve the task's data from a sandboxed job; the driver imports no task code")
    return p


def by_content(task: Path) -> bool:
    """Whether the task's recorded calls refer to tensors stored by content (an op's large weights on the arc-kstore
    volume): then every GPU job of the run mounts that volume read-only, so kar times candidates on the engine's own
    calls. Read as data (NumPy, no pickles)."""
    f = task / "recorded.npz"
    if not f.is_file():
        return False
    import numpy as np
    try:
        return any(k.endswith("@ref") for k in np.load(f, allow_pickle=False).files)
    except (OSError, ValueError):
        return False


def _gpu() -> str:
    """The run's GPU type, from the run's spec (read-only in the driver's sandbox)."""
    spec = Path(os.environ["ARC_HOME"]) / "runs" / os.environ["ARC_RUN"] / "spec.json"
    return json.loads(spec.read_text())["hardware"]["gpu"]


def _write(run_dir: Path, result: dict) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    tmp = run_dir / ".result.json.tmp"
    tmp.write_text(json.dumps(result, indent=1, default=str))
    os.replace(tmp, run_dir / "result.json")


def _outcome(run_dir: Path) -> dict:
    """The kar run's best so far: its candidate and, from its profile, the scored shapes' weighted mean times."""
    from kar.run.session import Run
    st = Run(str(run_dir)).state or {}
    best = st.get("best")
    if not best:
        return {}
    out = {"best": best, "candidate": str(run_dir / "candidates" / best / "kernel.py"),
           "speedup": st.get("best_score"), "sol": st.get("best_sol")}
    gap = run_dir / "evidence" / best / "gap.json"
    if gap.exists():
        rows = json.loads(gap.read_text()).get("rows") or []
        weight = sum(r["weight"] for r in rows) or 1
        for key, field in (("ref_us", "baseline_us"), ("best_us", "time_us"), ("floor_us", "floor_us")):
            if rows and all(r.get(field) is not None for r in rows):
                out[key] = sum(r["weight"] * r[field] for r in rows) / weight
    return out


def _stopped(signum, frame):
    raise SystemExit(128 + signum)


def main(argv: list[str]) -> int:
    a = _parser().parse_args(argv)
    run_dir = Path(a.run).resolve()
    result = {"cmd": a.cmd, "status": "failed", "reason": None}
    try:
        found = provenance.check(a.task, kar_repo=install.kar_repo(), dev=mode.dev(), **_signed_task_context())
        meta = _task_data(found, run_dir) if a.data_only else None
    except (provenance.ProvenanceError, verdict.VerdictError, data_only.DataOnlyRefused) as e:
        _write(run_dir, {**result, "status": "refused", "reason": f"task refused: {e}"})
        print(f"refusing the task: {e}", file=sys.stderr)
        return 2
    backend = {"kind": install.KIND, "gpu": _gpu(), **({"store": True} if by_content(Path(found["task"])) else {}),
               "max_boxes": max(1, int(a.lanes))}  # one box per agent: a team's evaluations need not queue behind one box
    signal.signal(signal.SIGTERM, _stopped)
    timer = threading.Timer(max(1.0, a.minutes * 60 - STOP_MARGIN_S), os.kill, (os.getpid(), signal.SIGTERM))
    timer.daemon = True
    timer.start()
    try:
        provenance.recheck(found)
        code = _run(a, Path(found["task"]), run_dir, backend)
        if meta is not None and run_dir.exists():
            data_only.record(run_dir, meta)
        result.update(status="ok" if code == 0 else "failed", reason=None if code == 0 else f"kar exited {code}")
    except SystemExit as e:
        timed_out = e.code == 128 + signal.SIGTERM
        made = (run_dir / "state.json").exists()
        ok = timed_out and a.cmd == "run" and made           # a team stopped at its deadline still has a best
        result.update(status="ok" if ok else "failed", reason="stopped: the minutes ran out" if timed_out
                      else f"kar exited {e.code}")
    except Exception as e:  # noqa: BLE001 - the orchestrator reads the reason from result.json
        result.update(status="failed", reason=f"{type(e).__name__}: {e}"[:2000])
    finally:
        timer.cancel()
    if a.cmd in ("init", "run") and (run_dir / "state.json").exists():
        result.update(_outcome(run_dir))
    _write(run_dir, result)
    return 0 if result["status"] == "ok" else 1


def _task_data(found: dict, run_dir: Path) -> dict:
    """The task's data from the sandboxed task-metadata job, bound to the files kar will freeze and to what the run
    (if it exists) was made with; then kar's task lookups are served from it."""
    from kar.task import spec
    task = spec.load(found["task"])                    # task.toml only: kar's loader imports nothing here
    data_only.allowed_refs(task)                        # a task-defined score or judge parser: refused before init
    meta = data_only.evaluate(found["task"], [p for p in (run_dir,) if p.exists()], split.nest(), install.kar_repo())
    data_only.check_refs(meta, task)
    data_only.compare_recorded(run_dir, meta)
    if task.sha() != meta["task_sha"]:
        raise data_only.DataOnlyRefused("the task-metadata job saw other task files than kar will freeze")
    data_only.register(found["task"], meta)
    data_only.install()
    return meta


def _signed_task_context() -> dict:
    """What checking a signed task needs: the ARC home, the run and its verify key (where they are there)."""
    home, run = os.environ.get("ARC_HOME"), os.environ.get("ARC_RUN")
    if not home or not run:
        return {}
    key_path = spool.Spool(Path(home), run, agent="").key
    if not key_path.exists():
        return {"home": home, "run": run}
    return {"home": home, "run": run, "key": verdict.load_key(key_path, dev=mode.dev())}


def _run(a, task: Path, run_dir: Path, backend: dict) -> int:
    if a.cmd in ("init", "run"):
        from kar.run.session import Run
        if not (run_dir / "run.json").exists():
            Run.create(str(task), str(run_dir), lanes=a.lanes, backend=backend)
        if a.cmd == "run":
            from kar.agents import drive
            drive.drive(str(run_dir), agents=[a.agent], agent_cmd=a.agent_cmd)
        return 0
    from kar.cli import main as kar_main
    from kar.task import spec
    loaded = spec.load(str(task))
    baseline = loaded.path(loaded.baseline)
    argv = [a.cmd, str(task), *([baseline] if a.cmd in ("eval", "profile") else []), "--backend",
            f"{install.KIND}:{backend['gpu']}:{backend['max_boxes']}", *(["--backend-opt", "store=1"] if backend.get("store") else []),
            "--out", str(run_dir)]
    return kar_main(argv)
