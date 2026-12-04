"""How much host memory one H200 container on Modal can have (the lead, 2026-12-04: the host prefix tier's ceiling).

Modal's docs state no number ("a maximum is enforced at Function or Sandbox creation time ... Requests exceeding the
maximum will be rejected with an InvalidError", modal.com/docs/guide/resources). So this asks: a Sandbox with one H200
and a memory request of N GiB, for growing N; a rejected request costs nothing, an accepted one starts the container,
which reports what the kernel gives it (/proc/meminfo MemTotal, the cgroup's memory.max, its CPUs and GPU) and exits.
Under a GPU lease at lane class (the lead, 2026-12-04 10:4x: the tier's fair size is one GPU's share of the node's host
RAM, the node the reference vLLM runs on too).

    python -m infra.bench.host_memory_probe [--sizes 256,512,768,1024,1536,2048]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
OUT = Path("/home/gaurav/Work/Compilers/autoresearch-claude/runs/analysis/modal-h200-host-memory.json")
REPORT = ("python3 -c \"import json,os;m=dict(l.split(':',1) for l in open('/proc/meminfo'));"
          "c=next((open(p).read().strip() for p in ('/sys/fs/cgroup/memory.max','/sys/fs/cgroup/memory/memory.limit_in_bytes')"
          " if os.path.exists(p)),None);print(json.dumps({'MemTotal':m['MemTotal'].strip(),'MemAvailable':m['MemAvailable'].strip(),"
          "'cgroup_memory_max':c,'cpus':os.cpu_count()}))\"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader")


def ask(app, image, gib: int) -> dict:
    import modal
    t0 = time.time()
    try:
        sb = modal.Sandbox.create("sleep", "300", app=app, image=image, gpu="H200", memory=gib * 1024, timeout=600)
    except Exception as e:  # noqa: BLE001 - a refusal is the answer
        return {"gib": gib, "accepted": False, "error": f"{type(e).__name__}: {e}"[:400], "s": round(time.time() - t0, 1)}
    try:
        p = sb.exec("bash", "-c", REPORT)
        p.wait()
        lines = p.stdout.read().strip().splitlines()
        seen = next(json.loads(line) for line in lines if line.startswith("{"))
        gpu = [line for line in lines if not line.startswith("{")]
        return {"gib": gib, "accepted": True, "container": seen, "gpu": gpu, "s": round(time.time() - t0, 1)}
    except Exception as e:  # noqa: BLE001
        return {"gib": gib, "accepted": True, "error": f"{type(e).__name__}: {e}"[:400]}
    finally:
        sb.terminate()


def main() -> int:
    import modal

    from arc.gpu_lease import gpu_lease
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", default="256,512,768,1024,1536,2048")
    a = ap.parse_args()
    app = modal.App.lookup("arc-hostmem-probe", create_if_missing=True)
    image = modal.Image.debian_slim()
    rows = []
    with gpu_lease(1, "lane-invent-hostmem-probe", wait_s=12 * 3600, poll_s=10, priority="lane", max_s=1800):
        for gib in [int(x) for x in a.sizes.split(",")]:
            r = ask(app, image, gib)
            rows.append(r)
            print(json.dumps(r), flush=True)
            if not r["accepted"]:
                break
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({"when": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "gpu": "H200", "asks": rows}, indent=1))
    print(OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
