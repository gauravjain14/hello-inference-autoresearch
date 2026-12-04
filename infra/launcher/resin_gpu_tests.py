"""Resin's model GPU tests on the product image (infra/launcher/resin_app.py), for qualifying the template engine on
an architecture its presets did not cover. A lane runs it from its own worktree; the GPU lease is main's.

    /home/gaurav/anaconda3/bin/python -m infra.launcher.resin_gpu_tests --label lane-i-attn --gpu H200 \
        models/cuda/tests/test_inkling2_attention.py [-k selector]
    ... --on cpu tests/test_http_server.py      CPU only, the image's compiled modules (no GPU, no lease)
    ... --on cargo resin-http                  CPU only, `cargo test` of those crates in the image's sources

Paths are relative to engine/resin of --src (default: this checkout). The lease takes its place in the GPU queue by its
label's class (arc/gpu_lease.py): a gate goes first, a lane-* test goes ahead of launcher runs, and a run's reservation
never holds it back. pytest keeps every temp folder (a fresh --basetemp and keep-all retention): nothing is deleted.
The result (pytest's per-test lines and the tail of its output) is written to state/resin_gpu_tests/<label>-<time>.json
in the canonical checkout.
"""
from __future__ import annotations

import argparse
import importlib
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from arc import remote_end  # noqa: E402
from arc.remote_end import record_of  # noqa: E402
from infra.launcher import detached  # noqa: E402


def run(paths: list[str], label: str, gpu: str = "H200", timeout: int = 3600, src: Path = ROOT,
        selector: str = "", file_s: int = 0, on: str = "gpu", record: Path | None = None, gpus: int = 1) -> dict:
    """pytest `paths` (relative to engine/resin of `src`) on 1x `gpu` under a GPU lease labelled `label`: the Modal
    function's result, plus the app's name and id and the lease's id. With `file_s`, each file runs in its own process,
    killed after `file_s` seconds, and no file starts unless its timeout fits in the function's `timeout`. `on` "cpu"
    (pytest) or "cargo" (`paths` are crate names) needs no GPU and takes no lease. `record`: where the Modal app's start
    and end are written (arc/remote_end.py); by default beside the results, in the lease log's folder."""
    if on != "gpu" and file_s:
        raise ValueError(f"file_s applies to the GPU run, not to on={on!r}")
    src = Path(src).resolve()
    app = f"neon-arc-{label}"
    # resin_app reads these at import
    if gpus < 1:
        raise ValueError(f"gpus must be at least 1, not {gpus}")
    # `gpus`: one container with that many GPUs (multi-GPU tests spawn their own ranks); the lease holds them all
    os.environ.update(ARC_RESIN_SRC=str(src), ARC_JOB_GPU=f"{gpu}:{gpus}", ARC_JOB_TIMEOUT=str(timeout), ARC_JOB_APP=app)
    tests = importlib.import_module("infra.launcher.resin_gpu_tests_app")
    from arc import gpu_lease as leases

    record = record or leases.LOG.parent / "resin_gpu_tests" / f"{label}-{time.strftime('%Y%m%d-%H%M%S')}.apps.jsonl"
    record.parent.mkdir(parents=True, exist_ok=True)
    # the app runs detached (infra/launcher/detached.py): a killed launcher loses nothing, and its lease's keeper (its own
    # scope) holds the GPU until Modal shows the app ended
    if on == "gpu":
        # the queue's order (arc/gpu_lease.decide), no hold of its own: a run's reservation never holds a lane test
        with leases.gpu_lease(gpus, label, wait_s=6 * 3600) as lease_id:
            remote_end.keep(lease_id, gpus, label, app, record, None)
            res = detached.call(tests.app, tests.pytest_gpu,
                                (paths, selector, file_s, max(0, timeout - 180) if file_s else 0), {}, record)
    else:
        lease_id = None
        res = detached.call(tests.app, tests.pytest_cpu if on == "cpu" else tests.cargo_test, (paths, selector), {},
                            record)
    res.update(label=label, src=str(src), paths=paths, selector=selector, on=on, app=app, lease_id=lease_id)
    return res


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("paths", nargs="+", help="test files, relative to engine/resin (--on cargo: crate names)")
    ap.add_argument("-k", dest="selector", default="")
    ap.add_argument("--label", required=True, help="the lease label, e.g. lane-i-attn")
    ap.add_argument("--gpu", default="H200")
    ap.add_argument("--gpus", type=int, default=1, help="GPUs in the one container (a multi-GPU test spawns its ranks)")
    ap.add_argument("--timeout", type=int, default=3600, help="the Modal function's timeout, seconds")
    ap.add_argument("--src", default=str(ROOT), help="the worktree whose engine/resin is tested")
    ap.add_argument("--file-timeout", type=int, default=0,
                    help="seconds: each file in its own process, killed after this long (0: one pytest run)")
    ap.add_argument("--on", choices=("gpu", "cpu", "cargo"), default="gpu",
                    help="gpu: pytest on a leased GPU; cpu: pytest without a GPU; cargo: cargo test without a GPU")
    a = ap.parse_args(argv)
    from arc.gpu_lease import ROOT as HOME

    out = HOME / "state" / "resin_gpu_tests" / f"{a.label}-{time.strftime('%Y%m%d-%H%M%S')}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    res = run(a.paths, a.label, a.gpu, a.timeout, Path(a.src), a.selector, a.file_timeout, a.on, record_of(out),
              gpus=a.gpus)
    out.write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != "tail"}, indent=1))
    print(f"[resin_gpu_tests] {out}")
    return 0 if res.get("rc") == 0 else 1


if __name__ == "__main__":  # from a snapshot of the commit, never the live tree (infra/launcher/snapshot.py)
    from infra.launcher import snapshot
    args = sys.argv[1:]
    if snapshot.current() is None and "--src" in args and args.index("--src") + 1 < len(args):
        i = args.index("--src") + 1  # the engine checkout under test: its own snapshot, named on the command line
        if Path(args[i]).resolve() != ROOT.resolve():
            args[i] = snapshot.make(Path(args[i]), os.environ.get("ARC_DIRTY_REASON"))["path"]
    snapshot.run_from_snapshot("infra.launcher.resin_gpu_tests", args, ROOT, os.environ.get("ARC_DIRTY_REASON"))
    sys.exit(main())
