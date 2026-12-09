"""Lane K's yield rule for higher-priority work: lane A's gates (lead, 2026-12-02 ~05:40) and lane M's L2 jobs (~06:40).

Lane K yields a GPU only when an open gate want cannot be satisfied because of lane K's slot: a gate (>= 4 GPUs, or
labelled lane_a-full-*) is waiting in the lease log (`want` with no acquire/unwant/release, pid alive) and it would fit
without lane K's GPU but does not fit with it. A gate that already holds its GPUs does not need lane K's slot.

    python kar/gate_wait.py           # before starting: block while starting would keep a waiting gate from fitting
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from arc.gpu_lease import CAP, LOG, _active, _alive  # noqa: E402


def _rows():
    return [json.loads(line) for line in open(LOG) if line.strip()]


def _is_gate(rec):
    """Wants lane K yields to: lane A's gates (>= 4 GPUs, or lane_a-full-*) and, from 2026-12-02 ~06:40, lane M's L2
    mixed-step dev jobs (lane-m-*, 1-2 GPUs), which rank above kar searches."""
    label = str(rec.get("label", ""))
    return rec.get("gpus", 0) >= 4 or label.startswith("lane_a-full") or label.startswith("lane-m-")


def open_gate_wants(rows=None):
    rows = _rows() if rows is None else rows
    wants = {}
    for r in rows:
        if r["op"] == "want":
            wants[r["id"]] = r
        elif r["op"] in ("acquire", "unwant", "release"):
            wants.pop(r["id"], None)
    return [v for v in wants.values() if _alive(v["pid"]) and _is_gate(v)]


def in_use(rows=None):
    rows = _rows() if rows is None else rows
    return sum(v["gpus"] for v in _active(rows).values())


def blocks_start(gpus=1):
    """Starting a `gpus`-GPU job now would keep some waiting gate from fitting."""
    rows = _rows()
    used = in_use(rows)
    return [w for w in open_gate_wants(rows) if used + w["gpus"] <= CAP < used + gpus + w["gpus"]]


def must_yield(mine=1):
    """A waiting gate does not fit now but would fit if lane K released its `mine` GPUs."""
    rows = _rows()
    used = in_use(rows)
    return [w for w in open_gate_wants(rows) if used + w["gpus"] > CAP >= used - mine + w["gpus"]]


def wait_to_start(gpus=1, poll=10):
    last = None
    while True:
        blocking = blocks_start(gpus)
        if not blocking:
            return
        names = sorted(w["label"] for w in blocking)
        if names != last:
            print(time.strftime("%H:%M:%S"), "waiting: starting would keep these gates from fitting:", names, flush=True)
            last = names
        time.sleep(poll)


if __name__ == "__main__":
    wait_to_start()
    print(time.strftime("%H:%M:%S"), "clear to start", flush=True)
