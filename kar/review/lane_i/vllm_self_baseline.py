"""vLLM against itself on the recorded long rows at prefill chunks 8192 (its default) and 1024, under a lane-i lease.
    python kar/review/lane_i/vllm_self_baseline.py <reference run id> <out dir>      (from the lane-i worktree)"""
import os, sys, json, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
MAIN = Path("/home/gaurav/Work/Compilers/autoresearch-claude")
run, out = sys.argv[1], Path(sys.argv[2])
os.environ.update(ARC_JOB_APP="arc-lane-i-vllm-self", ARC_JOB_GPU="H200:1", ARC_JOB_TIMEOUT="2400",
                  ARC_REF_IMAGE="vllm/vllm-openai:nightly@sha256:206f242402932fa9b6d1a9f8887a52f0ff591c9764ed6f06177ff211d8b5f02a")
import numpy as np
from arc import gpu_lease
from infra.launcher import vllm_rescore_app as m

oracle = MAIN / "runs" / run / "artifacts" / "reference" / "oracle"
rows = {i: np.load(oracle / f"row{i}.npz")["tokens"].tolist() for i in (12, 13)}
held = lambda: any(str(w.get("label", "")).startswith(("lane_a-", "run-")) for w in gpu_lease.wants())
with gpu_lease.gpu_lease(1, "lane-i-vllm-self", wait_s=4 * 3600, hold=held):
    with m.app.run() as running:
        res = m.rescore.remote("thinkingmachines/Inkling-2-Mini", "ed40e7da625f594fc9c4990f5f66be24873c22d7", 131072, rows, [8192, 1024])
        res["app_id"] = running.app_id
for chunk, files in res.pop("files").items():
    d = out / f"chunk{chunk}"; d.mkdir(parents=True)
    for r, b in files.items():
        (d / f"row{r}.npz").write_bytes(b)
        z = dict(np.load(d / f"row{r}.npz")); z["n_prompt"] = np.load(oracle / f"row{r}.npz")["n_prompt"]; np.savez(d / f"row{r}.npz", **z)
(out / "meta.json").write_text(json.dumps(res, indent=1, default=str)); print(json.dumps(res, default=str)[:1500])
