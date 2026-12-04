"""Run the K1 review tests on one H200 (Modal app arc-lane-k-review-k1, engine image, under the project GPU lease).

One container, one pytest process per variant (a planted address bug may fault and poison its CUDA context):
  clean         committed kernel: the op test (4 modes), the hazard probes, the prefill translation tests
  no_offset     planted copy: storage_offset ignored            -> the op test must fail
  dense_stride  planted copy: page stride = tokens x row bytes  -> the op test must fail
  int32_addr    planted copy: int32 row address                 -> the op test passes (blind spot); large-pool probe fails

The engine's live model package and op tests come from this worktree (ARC_ENGINE_ROOT), as in kar/engine_bench.py.

    python kar/review/modal_review.py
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

image = (resin_app.image
         .add_local_dir(HERE, "/opt/review", ignore=["**/__pycache__", "results"])
         .add_local_dir(WT / "kar" / "tasks" / "K1_sparse_mla", "/opt/k1task", ignore=["**/__pycache__"]))
app = modal.App("arc-lane-k-review-k1")

RUNS = [
    ("clean", ["test_negative_control.py", "test_k1_hazards.py", "test_prefill_rows_hazard.py"]),
    ("no_offset", ["test_negative_control.py"]),
    ("dense_stride", ["test_negative_control.py"]),
    ("int32_addr", ["test_negative_control.py", "test_k1_hazards.py::test_address_invariance_large_pool"]),
]


def _outcomes(junit):
    import xml.etree.ElementTree as ET
    out = {}
    if not os.path.exists(junit):
        return out
    for case in ET.parse(junit).getroot().iter("testcase"):
        name = f"{case.get('classname', '').split('.')[-1]}::{case.get('name')}"
        status, message = "passed", ""
        for tag in ("failure", "error", "skipped"):
            node = case.find(tag)
            if node is not None:
                status = "xfailed" if tag == "skipped" and node.get("type") == "pytest.xfail" else tag
                message = (node.get("message") or "")[:400]
        out[name] = {"status": status, "message": message}
    return out


@app.function(image=image, gpu="H200", cpu=8, memory=65536, timeout=2400, volumes=resin_app.VOLUMES)
def review() -> dict:
    import subprocess
    resin_app._prepare_runtime()
    result = {"gpus": resin_app.gpu_names(), "runs": []}
    for variant, targets in RUNS:
        report, junit = f"/tmp/optest_{variant}.jsonl", f"/tmp/junit_{variant}.xml"
        env = {**os.environ, "ARC_REVIEW_K1_VARIANT": variant, "ARC_OPTEST_REPORT": report,
               "ARC_REVIEW_K1TASK": "/opt/k1task", "PYTHONPATH": os.environ.get("PYTHONPATH", "") + ":/opt/review"}
        argv = [resin_app.VENV_PY, "-m", "pytest", "-rA", "-s", "-p", "no:cacheprovider", f"--junitxml={junit}",
                *[f"/opt/review/{t}" for t in targets]]
        t = time.time()
        proc = subprocess.run(argv, capture_output=True, text=True, env=env, cwd="/tmp")
        records = []
        if os.path.exists(report):
            records = [json.loads(x) for x in open(report).read().splitlines() if x.strip()]
        result["runs"].append({
            "variant": variant, "rc": proc.returncode, "seconds": round(time.time() - t, 1),
            "outcomes": _outcomes(junit), "optest_records": records,
            "tail": proc.stdout[-5000:] + "\n--stderr--\n" + proc.stderr[-2000:]})
    return result


def main():
    from arc.gpu_lease import gpu_lease
    tag = time.strftime("%Y%m%d-%H%M%S")
    with gpu_lease(1, "lane-k-review-k1", poll_s=2) as lease:
        with modal.enable_output(), app.run() as running:
            app_id = running.app_id
            res = review.remote()
    res.update({"modal_app": "arc-lane-k-review-k1", "modal_app_id": app_id, "lease_id": lease, "tag": tag})
    out = HERE / "results" / f"review_k1_{tag}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(res, indent=1))
    for run in res["runs"]:
        print(f"== {run['variant']} rc={run['rc']} {run['seconds']} s")
        for name, o in run["outcomes"].items():
            print(f"   {o['status']:8s} {name}  {o['message'][:160]}")
        for rec in run["optest_records"]:
            if rec.get("test") == "K1_native_attention":
                print("   optest", {k: rec.get(k) for k in ("mode", "rel_l2", "standin_rel_l2", "empty_row_max_abs",
                                                           "graph_equal")})
    print("app", app_id, "saved", out)


if __name__ == "__main__":
    main()
