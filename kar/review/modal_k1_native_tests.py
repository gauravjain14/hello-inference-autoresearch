"""Run the K1 native op tests (engine/resin/models/cuda/tests/test_deepseek_v41_k1_native_gpu.py) and their negative
control on one H200: Modal app arc-lane-k-k1-native-tests, the engine image of this worktree's infra/h200/resin_app.py,
under the project GPU lease. Adapted from modal_review.py; the plants are applied by k1_native_plants.py.

  clean     one pytest process, every test case
  plants    int32_addr, window_off_by_one, no_empty_guard: one pytest process per test case, so a plant that faults
            (an illegal address poisons the CUDA context) cannot fail the cases after it

The engine's live model package and op tests come from this worktree (ARC_ENGINE_ROOT), as in modal_review.py.

    python kar/review/modal_k1_native_tests.py            # clean + every plant
    python kar/review/modal_k1_native_tests.py clean      # only the named variants
"""
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
WT = HERE.parents[1] if len(HERE.parents) > 1 else HERE   # in the container this file sits at /root
os.environ.setdefault("ARC_ENGINE_ROOT", str(WT / "engine" / "resin"))
sys.path.insert(0, str(WT))
sys.path.insert(0, "/home/gaurav/Work/Compilers/autoresearch-claude")

import modal  # noqa: E402

try:
    from infra.h200 import resin_app  # noqa: E402
except ImportError:  # inside the container
    import resin_app  # noqa: E402

APP = "arc-lane-k-k1-native-tests"
image = resin_app.image.add_local_dir(HERE, "/opt/review", ignore=["**/__pycache__", "results"])
app = modal.App(APP)
TESTS = "/opt/arc/tests/models_cuda_tests"
FILE = "test_deepseek_v41_k1_native_gpu.py"
PLANTS = ["int32_addr", "window_off_by_one", "no_empty_guard"]


def _outcomes(junit):
    import xml.etree.ElementTree as ET
    out = {}
    if not os.path.exists(junit):
        return out
    for case in ET.parse(junit).getroot().iter("testcase"):
        name = case.get("name")
        status, message = "passed", ""
        for tag in ("failure", "error", "skipped"):
            node = case.find(tag)
            if node is not None:
                status, message = tag, (node.get("message") or "")[:400]
        out[name] = {"status": status, "message": message}
    return out


@app.function(image=image, gpu="H200", cpu=8, memory=65536, timeout=2400, volumes=resin_app.VOLUMES)
def run_tests(variants: list[str]) -> dict:
    import subprocess
    resin_app._prepare_runtime()
    py = resin_app.VENV_PY
    base_env = {**os.environ, "PYTHONPATH": os.environ.get("PYTHONPATH", "") + ":/opt/review"}
    collect = subprocess.run([py, "-m", "pytest", "--collect-only", "-q", "-p", "no:cacheprovider", FILE],
                             capture_output=True, text=True, env=base_env, cwd=TESTS)
    nodes = [line.strip() for line in collect.stdout.splitlines() if line.startswith(FILE + "::")]
    result = {"gpus": resin_app.gpu_names(), "nodes": nodes, "collect_tail": collect.stdout[-1500:], "runs": []}
    plan = [("clean", [FILE])] if "clean" in variants else []
    plan += [(plant, [node]) for plant in PLANTS if plant in variants for node in nodes]
    for index, (variant, targets) in enumerate(plan):
        report, junit = f"/tmp/optest_{index}.jsonl", f"/tmp/junit_{index}.xml"
        env = {**base_env, "ARC_REVIEW_K1_VARIANT": variant, "ARC_OPTEST_REPORT": report}
        argv = [py, "-m", "pytest", "-rA", "-s", "-p", "no:cacheprovider", "-p", "k1_native_plants",
                f"--junitxml={junit}", *targets]
        t = time.time()
        proc = subprocess.run(argv, capture_output=True, text=True, env=env, cwd=TESTS, timeout=1200)
        records = []
        if os.path.exists(report):
            records = [json.loads(x) for x in open(report).read().splitlines() if x.strip()]
        result["runs"].append({
            "variant": variant, "targets": targets, "rc": proc.returncode, "seconds": round(time.time() - t, 1),
            "outcomes": _outcomes(junit), "optest_records": records,
            "tail": proc.stdout[-4000:] + "\n--stderr--\n" + proc.stderr[-1500:]})
    return result


def main():
    from arc.gpu_lease import gpu_lease
    variants = sys.argv[1:] or ["clean", *PLANTS]
    tag = time.strftime("%Y%m%d-%H%M%S")
    with gpu_lease(1, "lane-k-k1-tests", poll_s=2) as lease:
        with modal.enable_output(), app.run() as running:
            app_id = running.app_id
            res = run_tests.remote(variants)
    res.update({"modal_app": APP, "modal_app_id": app_id, "lease_id": lease, "tag": tag, "variants": variants})
    out = HERE / "results" / f"k1_native_tests_{tag}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(res, indent=1))
    print("gpus", res["gpus"])
    for run in res["runs"]:
        print(f"== {run['variant']} {run['targets']} rc={run['rc']} {run['seconds']} s")
        for name, o in run["outcomes"].items():
            print(f"   {o['status']:8s} {name}  {o['message'][:200]}")
        for rec in run["optest_records"]:
            print("   record", {k: v for k, v in rec.items() if k != "gpu"})
    print("app", app_id, "saved", out)


if __name__ == "__main__":
    main()
