"""Measure one engine configuration on a trace, on a GPU of its own (docs/live_loop.md, "The live loop, running").

The job is the product's own engine job (infra/launcher/job.py resin): it starts the engine, scores the benchmark
questions, then replays the run's trace (runs/<run>/inputs/trace.jsonl) through the load harness. It takes the GPU
through arc.gpu_lease and gives it back only after Modal shows the job ended (arc/remote_end.py).
"""
from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path

from arc import remote_end
from arc.gpu_lease import gpu_lease, mine
from arc.ledger import ROOT
from arc.spec import RunSpec, app_job, app_name

from arc import env as arc_env

PY = arc_env.python_bin()
CODE = Path(__file__).resolve().parents[2]  # the checkout this code runs from


def _not_before() -> float:
    """The operator's "no GPU for a re-run before this time" (unix seconds in runs/gpu_not_before, read again each time,
    so it can be moved while a re-run waits)."""
    try:
        return float((ROOT / "runs" / "gpu_not_before").read_text())
    except (OSError, ValueError):
        return 0.0


def measure(rid: str, spec: RunSpec, *, tag: str, engine_config: dict, conc: list[int], duration_s: int, src: Path,
            oracle_file: str | None, timeout_s: int = 2400, note=None) -> dict:
    """One engine job. engine_config overrides the model's preset ({"prefix_cache": false, ...}); oracle_file names the
    reference's benchmark questions (None: speed only). Returns the job's result, or {"error": ...}."""
    d = ROOT / "runs" / rid / "jobs" / tag
    d.mkdir(parents=True, exist_ok=True)
    params = {"spec": spec.model_dump(), "timeout_s": timeout_s, "oracle_file": oracle_file, "conc": conc,
              "duration_s": duration_s, "resin_src": str(src), "diagnostic": False, "profile": False,
              "engine_config": {k: v for k, v in engine_config.items() if k != "env"},
              "engine_env": engine_config.get("env") or {}, "job_suffix": tag,
              "skip_accuracy": oracle_file is None,
              "reliability": {**spec.reliability.model_dump(), "allowance_s": 600}}
    (d / "params.json").write_text(json.dumps(params, indent=1, default=str))
    out, app = d / "result.json", app_name(rid, app_job("resin", params))
    record = remote_end.record_of(out)
    n, label = spec.hardware.count, f"run-{rid}-{tag}"
    while time.time() < _not_before():
        time.sleep(1.0)
    with gpu_lease(n, label, wait_s=4 * 3600):
        if note:
            note(f"{tag}: GPU leased, the engine job is starting")
        lease = mine(label)
        if lease:
            remote_end.keep(lease, n, label, app, record, rid)
        remote_end.note_event(record, "spawning")
        with open(d / "job.log", "ab") as log:
            p = subprocess.Popen([PY, "-m", "infra.launcher.job", "resin", "--run", rid, "--params",
                                  str(d / "params.json"), "--out", str(out)], cwd=str(CODE), stdout=log,
                                 stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True,
                                 env={**os.environ, "ARC_HOME": str(ROOT), "PYTHONUNBUFFERED": "1"})
        remote_end.note_event(record, "spawned", pid=p.pid, born=remote_end.born(p.pid))
        try:
            p.wait(timeout_s + 1800)
        except BaseException:
            remote_end.stop_process(p)
            raise
        finally:
            remote_end.confirm(app, record)
    try:
        res = json.loads(out.read_text())
    except (OSError, ValueError):
        res = {"error": f"the engine job wrote no result; see {d / 'job.log'}"}
    res["tag"], res["finished_at"] = tag, time.time()
    return res


def export_lines(res: dict) -> list:
    """The per-request lines of the job's replay (aiperf's profile_export.jsonl), for the reference profile."""
    out: list = []
    for rel in res.get("artifacts") or []:
        p = ROOT / rel if not os.path.isabs(str(rel)) else Path(rel)
        if p.name == "profile_export.jsonl":
            for ln in p.read_text().splitlines():
                try:
                    out.append(json.loads(ln))
                except ValueError:
                    out.append(None)
    return out


def main(argv: list[str] | None = None) -> int:
    import argparse
    ap = argparse.ArgumentParser(prog="python -m arc.live.measure", description=__doc__.split("\n\n")[0])
    ap.add_argument("run")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--config", default="{}", help="JSON engine settings over the model's preset")
    ap.add_argument("--conc", type=int, nargs="+", required=True)
    ap.add_argument("--seconds", type=int, default=240)
    ap.add_argument("--src", type=Path, required=True)
    ap.add_argument("--oracle")
    a = ap.parse_args(argv)
    remote_end.interrupt_on_sigterm()
    spec = RunSpec.model_validate(json.loads((ROOT / "runs" / a.run / "spec.json").read_text()))
    res = measure(a.run, spec, tag=a.tag, engine_config=json.loads(a.config), conc=a.conc, duration_s=a.seconds,
                  src=a.src, oracle_file=a.oracle, note=lambda s: print(s, flush=True))
    print(json.dumps({k: res.get(k) for k in ("error", "app_id", "accuracy", "points", "engine_config")}, indent=1,
                     default=str)[:3000])
    return 1 if res.get("error") else 0


if __name__ == "__main__":
    raise SystemExit(main())
