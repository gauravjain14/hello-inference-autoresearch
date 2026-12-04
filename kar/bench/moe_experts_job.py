"""Run kar/bench/moe_experts_bench.py on one H200 in the engine image, under a 1-GPU lease of the launch class, and
keep its result (docs/moe_experts.md).

    python kar/bench/moe_experts_job.py OUT.json [--label NAME] [--priority launch]

The image is infra/launcher/resin_app.py's, with this checkout's resin_models_cuda mounted live, plus the bench and the
engine's expert test fixtures (the FP32 reference). The Humming kernel cache is the engine's (arc-launch-kernels).
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

_HERE = Path(__file__).resolve()
# The checkout locally; in the container this module sits at /root, next to the automounted infra package
ROOT = _HERE.parents[2] if len(_HERE.parents) > 2 else _HERE.parent
sys.path.insert(0, str(ROOT))

import modal  # noqa: E402

from infra.launcher import resin_app  # noqa: E402

BENCH = ROOT / "kar" / "bench" / "moe_experts_bench.py"
TESTS = ROOT / "engine" / "resin" / "models" / "cuda" / "tests"
image = (resin_app.image
         .add_local_file(BENCH, "/opt/moe_bench/moe_experts_bench.py")
         .add_local_dir(TESTS, "/opt/moe_bench/tests", ignore=["**/__pycache__"])
         .add_local_python_source("infra"))  # this module imports infra.launcher.resin_app in the container too
app = modal.App("neon-arc-moe-experts-bench")


@app.function(image=image, gpu="H200:1", cpu=8.0, memory=65536, timeout=5400, volumes=resin_app.VOLUMES)
def bench(validate: str = "") -> dict:
    out = "/tmp/moe_experts_bench.json"
    if validate:
        p = subprocess.run([resin_app.VENV_PY, "/opt/moe_bench/moe_experts_bench.py", out, "--validate", validate],
                           capture_output=True, text=True, timeout=5200)
        res = json.loads(Path(out).read_text()) if Path(out).exists() else {"error": "no result file"}
        res["_rc"], res["_stdout_tail"], res["_stderr_tail"] = p.returncode, p.stdout[-20000:], p.stderr[-8000:]
        return res
    tests = subprocess.run([resin_app.VENV_PY, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-k", "paired",
                            "/opt/moe_bench/tests/test_inkling2_experts.py"], capture_output=True, text=True, timeout=1800,
                           cwd="/opt/moe_bench/tests")
    p = subprocess.run([resin_app.VENV_PY, "/opt/moe_bench/moe_experts_bench.py", out], capture_output=True, text=True,
                       timeout=5200)
    res = json.loads(Path(out).read_text()) if Path(out).exists() else {"error": "no result file"}
    res["_rc"], res["_stdout_tail"], res["_stderr_tail"] = p.returncode, p.stdout[-20000:], p.stderr[-8000:]
    res["_tests"] = {"rc": tests.returncode, "tail": (tests.stdout + tests.stderr)[-6000:]}
    return res


@app.function(image=image, cpu=1.0, memory=2048, timeout=600)
def ping() -> dict:
    """The container imports this module and sees the bench files (no GPU)."""
    return {"venv": resin_app.VENV_PY, "bench": Path("/opt/moe_bench/moe_experts_bench.py").exists(),
            "tests": Path("/opt/moe_bench/tests/test_inkling2_experts.py").exists()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--label", default="lane-v2-moe-experts-bench")
    ap.add_argument("--priority", default="launch")
    ap.add_argument("--validate", default="", help="a JSON spec of M-block winners to validate as a tuning table")
    ap.add_argument("--after", nargs="*", default=[],
                    help="lease labels that must have acquired before this job posts its want (a reorder)")
    ap.add_argument("--ping", action="store_true", help="check the container side without a GPU and exit")
    a = ap.parse_args()
    if a.ping:
        with modal.enable_output(), app.run():
            print(ping.remote(), flush=True)
        return
    from arc.gpu_lease import LOG, gpu_lease, parse

    while a.after:  # the lead's reorder: post the want only once these have their GPUs
        got = {r.get("label") for r in parse(LOG.read_text()) if r.get("op") == "acquire"}
        missing = [x for x in a.after if x not in got]
        if not missing:
            break
        if missing != getattr(main, "_last", None):
            print(f"[job] {time.strftime('%H:%M:%S')} waiting for {len(missing)} leases to acquire before posting: "
                  f"{missing}", flush=True)
            main._last = missing
        time.sleep(30)

    t0 = time.time()
    from arc.remote_end import guarded

    # guarded: the lease is held (by a keeper) until Modal lists the app as stopped
    with modal.enable_output(), guarded(gpu_lease(1, a.label, wait_s=6 * 3600, poll_s=15, priority=a.priority), app,
                                        label=a.label, run="kernel-bench-1204", gpus=1):
        print(f"[job] lease after {time.time() - t0:.0f} s; starting", flush=True)
        res = bench.remote(a.validate)
    res["_lease_wait_s"] = round(time.time() - t0, 1)
    a.out.write_text(json.dumps(res, indent=1, default=str))
    print(f"[job] wrote {a.out} rc={res.get('_rc')}", flush=True)


if __name__ == "__main__":
    main()
