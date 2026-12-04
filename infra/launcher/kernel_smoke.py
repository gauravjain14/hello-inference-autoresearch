"""The cheapest GPU proof of the kernel loop's two box programs: the bound probe (arc/kernel_probe.py) and the correctness
check (arc/kernel_check.py) on a small BF16 matrix product with a right and a wrong kernel.

    python -m infra.launcher.kernel_smoke --dir OUT --local                   a box on this machine, no GPU
    python -m infra.launcher.kernel_smoke --dir OUT --gpu H200 --rid NAME     one Modal H200 for about 3 minutes (costs money)

Writes OUT/smoke.json. It goes through infra/launcher/gpu_job.py, the same driver a run's boxes use. The GPU form takes no
GPU lease: only run it with the lease held or the machine's GPUs free.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from arc import gpu_jobs, kernel_tasks  # noqa: E402
from arc.spec import GPUS, app_name  # noqa: E402

REFERENCE = ("import torch\n\n\ndef reference(x, w):\n    return (x.float() @ w.float()).to(x.dtype)\n\n\n"
             "def from_numpy(a, device):\n    return [torch.from_numpy(v).to(device).to(torch.bfloat16) for v in a]\n")
KERNELS = {"right": "import torch\n\n\ndef kernel_fn(x, w):\n    return torch.mm(x.float(), w.float()).to(x.dtype)\n",
           "wrong": "import torch\n\n\ndef kernel_fn(x, w):\n    return (x.half() @ w.half()).to(x.dtype) * 1.03\n"}
SITE = {"site": "smoke_gemm", "family": "gemm", "regimes": {"decode b8": {"us": 50.0, "calls": 1, "shapes": [
    {"count": 1, "tensors": [{"name": "x", "role": "in", "shape": [8, 4096], "dtype": "bf16", "std": 1.0},
                             {"name": "w", "role": "weight", "shape": [4096, 4096], "dtype": "bf16", "std": 0.02},
                             {"name": "y", "role": "out", "shape": [8, 4096], "dtype": "bf16"}]}]}}}
MAIN = ("set -e\npython kernel_probe.py --out probe.json\n"
        "for k in right wrong; do python kernel_check.py --task task --kernel $k.py --out $k.json; done\n")


def build(d: Path, gpu: str) -> None:
    files = kernel_tasks.write(SITE, task="smoke", attempt_no=0, base_commit="0" * 40, profile="P0",
                               probe=kernel_tasks.spec_sheet(GPUS[gpu]), baseline="from reference import reference as kernel_fn\n",
                               base_kernel="engine", reference=REFERENCE, arch="sm_" + GPUS[gpu]["cc"].replace(".", ""),
                               measured={"decode b8": 50.0})
    body = {f"task/{k}": v for k, v in files.items()} | {f"{k}.py": v for k, v in KERNELS.items()} | {"run.sh": MAIN}
    body |= {n: (ROOT / "arc" / n).read_text() for n in ("kernel_probe.py", "kernel_check.py")}
    for rel, text in body.items():
        f = d / "inputs" / "in" / rel
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(text)
    gpu_jobs.pack(d / "inputs", d / "inputs.tar")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", type=Path, required=True)
    ap.add_argument("--gpu", default="H200")
    ap.add_argument("--rid", default="kernel-smoke")
    ap.add_argument("--local", action="store_true")
    a = ap.parse_args()
    if a.dir.exists():
        ap.error(f"{a.dir} exists: name a new folder")
    a.dir.mkdir(parents=True)
    build(a.dir, a.gpu)
    st = gpu_jobs.settings()
    params = {"backend": "local" if a.local else "modal", "app": app_name(a.rid, "job"), "tags": {"arc_run": a.rid}, "attempt": 1,
              "image": st["images"]["cuda-torch"], "gpu": f"{GPUS[a.gpu]['modal']}:1", "gpus": 1, "lifetime_s": 900,
              "command_s": 720, "grace_s": gpu_jobs.GRACE_S, "inputs_tar": str(a.dir.resolve() / "inputs.tar"), "workdir": "in",
              "command": ["bash", "run.sh"], "env": {}, "outputs": ["*.json"], "progress": None, "cache_volume": None,
              "live_dir": str(a.dir.resolve() / "live"), "job_dir": str(a.dir.resolve()), "max_output_bytes": 8 << 20,
              "max_output_files": 20}
    (a.dir / "params.json").write_text(json.dumps(params, indent=1))
    subprocess.run([sys.executable, "-m", "infra.launcher.gpu_job", "--params", str(a.dir / "params.json"), "--out",
                    str(a.dir / "result.json")], cwd=str(ROOT))
    out = {"job": json.loads((a.dir / "result.json").read_text())}
    if (a.dir / "outputs.tar").exists():
        with tarfile.open(a.dir / "outputs.tar") as t:
            for n in ("probe", "right", "wrong"):
                try:
                    out[n] = json.loads(t.extractfile(f"{n}.json").read())
                except KeyError:
                    out[n] = None
    ok = bool((out.get("right") or {}).get("pass")) and (out.get("wrong") or {}).get("pass") is False
    out["summary"] = {"right kernel passes, wrong one is rejected": ok, "probe": (out.get("probe") or {}).get("source"),
                      "seconds": out["job"].get("box_seconds"), "device": (out.get("right") or {}).get("device"),
                      "why": {n: (out.get(n) or {}).get("why") for n in ("right", "wrong")}}
    (a.dir / "smoke.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out["summary"], indent=1))
    return 0 if ok and (a.local or out["summary"]["probe"] == "measured") else 1


if __name__ == "__main__":
    sys.exit(main())
