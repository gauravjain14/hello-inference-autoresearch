"""Run one lane-K command under a 1-GPU lease (the project-wide 5-GPU cap) and log it to the ledger.

    python kar/lease.py LABEL -- kar/bin/karl run kar/tasks/K1_sparse_mla ...
"""
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from arc import ledger  # noqa: E402
from arc.gpu_lease import gpu_lease  # noqa: E402


def main():
    label = sys.argv[1]
    cmd = sys.argv[sys.argv.index("--") + 1:]
    t = time.time()
    with gpu_lease(1, label, wait_s=8 * 3600, poll_s=2):
        ledger.append("dsv41-h200", "kar", {"kind": "lane_k_job_start", "tag": label, "cmd": " ".join(cmd)})
        rc = subprocess.call(cmd)
    ledger.append("dsv41-h200", "kar", {"kind": "lane_k_job_done", "tag": label, "rc": rc,
                                         "minutes": round((time.time() - t) / 60, 1)})
    sys.exit(rc)


if __name__ == "__main__":
    main()
