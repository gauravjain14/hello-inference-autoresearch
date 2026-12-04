"""Lane D launcher for `arc-io-resin`: every GPU run holds a 1-GPU lease (5-GPU cap) and is appended to the ledger
(stream `lane_d`).

    python -m infra.io.launch observe --minutes 30          # 1x H200: Resin gpt-oss-20b + tap + load + tunnel
    python -m infra.io.launch feed                          # print the current feed record (no token)
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)

import modal  # noqa: E402

from arc import ledger  # noqa: E402
from arc.gpu_lease import gpu_lease  # noqa: E402
from infra.io import io_app  # noqa: E402

RUN = "dsv41-h200"
STREAM = "lane_d"


def _commit() -> str:
    sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout
    io = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=str(io_app.IO), capture_output=True,
                        text=True).stdout
    return f"arc {sha.strip()} · io {io.strip()}"


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("observe")
    p.add_argument("--minutes", type=float, default=30)
    p.add_argument("--workloads", default="chat agentic burst rag spec")
    p.add_argument("--speed", type=float, default=4.0)
    p.add_argument("--gmu", type=float, default=0.25)
    p.add_argument("--max-batch", type=int, default=64)
    p.add_argument("--moe", type=int, default=1)
    p.add_argument("--ab-rounds", type=int, default=0, help="first measure tap overhead: rounds of no-tap/tap")
    p.add_argument("--ab-workloads", default="burst chat")
    p.add_argument("--ab-configs", default="none,tap+moe", help="comma list of none, tap, tap+moe")
    sub.add_parser("feed")
    sub.add_parser("check")
    a = ap.parse_args()
    if a.cmd == "check":  # CPU only: no GPU lease needed
        with modal.enable_output(), io_app.app.run() as running:
            result = io_app.check_image.remote()
        print(json.dumps({"app_id": running.app_id, **result}, indent=1))
        return
    if a.cmd == "feed":
        rec = modal.Dict.from_name(io_app.DICT).get("current") or {}
        print(json.dumps({k: v for k, v in rec.items() if k != "token"}, indent=1, default=str))
        return
    tag = time.strftime("%Y%m%d-%H%M%S") + "-observe"
    commit = _commit()
    ledger.append(RUN, STREAM, {"kind": "io_observe_start", "tag": tag, "minutes": a.minutes, "commit": commit,
                                "summary": f"Lane D dev run: Resin gpt-oss-20b on 1x H200 with the inference-observe "
                                           f"tap, {a.workloads} at {a.speed}x for {a.minutes:g} min"})
    t = time.time()
    with gpu_lease(1, f"lane_d-observe-{tag}"):
        with modal.enable_output(), io_app.app.run() as running:
            app_id = running.app_id
            result = io_app.observe.remote(tag, minutes=a.minutes, workloads=a.workloads, speed=a.speed, gmu=a.gmu,
                                           max_batch=a.max_batch, moe=a.moe, ab_rounds=a.ab_rounds,
                                           ab_workloads=a.ab_workloads, ab_configs=a.ab_configs)
    out = os.path.join(ROOT, "runs", RUN, "artifacts", "lane_d")
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, f"{tag}.json"), "w") as f:
        json.dump({"app_id": app_id, **result}, f, indent=1, default=str)
    ledger.append(RUN, STREAM, {"kind": "io_observe_done", "tag": tag, "app_id": app_id, "commit": commit,
                                "minutes": round((time.time() - t) / 60, 2), "gpus": result.get("gpus"),
                                "error": result.get("error"), "engine": result.get("engine"),
                                "load": [{k: r.get(k) for k in ("workload", "requests", "ok", "ttft_ms",
                                                                "output_tok_per_s")} for r in result.get("load", [])],
                                "ab": [{k: r.get(k) for k in ("round", "config", "tap", "workload", "ok", "ttft_ms", "e2e_ms",
                                                              "output_tok_per_s")} for r in result.get("ab", [])],
                                "artifact": f"runs/{RUN}/artifacts/lane_d/{tag}.json"})
    print(json.dumps({k: v for k, v in result.items() if k not in ("engine_log_tail",)}, indent=1, default=str)[:4000])
    if result.get("engine_log_tail"):
        print(result["engine_log_tail"][-4000:])


if __name__ == "__main__":
    main()
