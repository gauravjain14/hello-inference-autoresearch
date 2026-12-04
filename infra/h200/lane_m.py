"""Lane M launcher: decode-step structure work. GPU lease around every Modal GPU call, ledger stream `lane_m`.

  python -m infra.h200.lane_m bench1 [--flags K=V,...] [--tokens N]     # 1x H200 truncated model + DSpark
  python -m infra.h200.lane_m bench4 [--flags ...] [--rows 0,3,...]     # 4x H200 full model (+ parity rows)
  python -m infra.h200.lane_m optests [-k EXPR]                          # 1x H200 lane M op tests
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
from infra.h200 import lane_m_app as M  # noqa: E402

RUN = "dsv41-h200"
STREAM = "lane_m"
OUT = os.path.join(ROOT, "runs", RUN, "artifacts", "lane_m")


def _commit() -> str:
    sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout
    dirty = subprocess.run(["git", "status", "--porcelain", "engine/resin", "infra/h200"], cwd=ROOT,
                           capture_output=True, text=True).stdout.strip()
    return sha.strip() + ("+dirty" if dirty else "")


def _save(name: str, payload: dict) -> str:
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, name)
    with open(path, "w") as f:
        json.dump(payload, f, indent=1, default=str)
    return path


def _run(fn, *args, gpus: int, label: str, **kwargs):
    commit = _commit()
    t = time.time()
    # Multi-GPU confirmation runs poll faster so a full 4-GPU window is not always taken by 1-GPU jobs first.
    with gpu_lease(gpus, label, wait_s=4 * 3600, poll_s=3 if gpus > 1 else 20):
        with modal.enable_output(), M.app.run() as running:
            app_id = running.app_id
            result = fn.remote(*args, **kwargs)
    return result, {"commit": commit, "app_id": app_id, "minutes": round((time.time() - t) / 60, 2)}


def _flags(text: str) -> dict:
    out = {}
    for item in filter(None, text.split(",")):
        key, _, value = item.partition("=")
        out[key.strip()] = value.strip()
    return out


def _bench_summary(bench: dict | None) -> dict:
    if not bench:
        return {}
    tl = bench.get("timeline") or {}
    return {"replay_ms": bench.get("replay_ms"), "phases_ms": bench.get("phases_ms"),
            "engine": bench.get("engine"), "shape": bench.get("shape"),
            "timeline": {k: tl.get(k) for k in ("events", "kernel", "memcpy", "memset", "span_us", "busy_us",
                                                "gap_us", "gap_us_lt100", "n_gaps", "gap_p50_us", "sum_dur_us",
                                                "dur_p50_us", "n_lt5us", "sum_lt5us", "phases")},
            "repeats": bench.get("timeline_repeats"), "lane_m_flags": bench.get("lane_m_flags")}


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("bench1")
    p.add_argument("--flags", default="")
    p.add_argument("--tokens", type=int, default=96)
    p.add_argument("--draft", type=int, default=3)
    p.add_argument("--note", default="")
    p = sub.add_parser("bench4")
    p.add_argument("--flags", default="")
    p.add_argument("--tokens", type=int, default=128)
    p.add_argument("--draft", type=int, default=3)
    p.add_argument("--rows", default="", help="oracle rows for the parity pass ('' = none, 'all')")
    p.add_argument("--oracle", default="vllm_ref/20261201-200057-oracle-c1/oracle.json")
    p.add_argument("--note", default="")
    p = sub.add_parser("optests")
    p.add_argument("-k", default="")
    p.add_argument("--files", default="test_lane_m_gpu.py")
    a = ap.parse_args()
    stamp = time.strftime("%Y%m%d-%H%M%S")
    if a.cmd == "bench1":
        flags = _flags(a.flags)
        tag = f"{stamp}-b1"
        result, meta = _run(M.bench1, tag, flags, a.draft, a.tokens, gpus=1, label=f"lane-m-bench1-{tag}")
        path = _save(f"bench1_{tag}.json", {**meta, **result})
        status = result.get("status", {})
        bench = status.get("bench")
        rec = {"kind": "decode_bench_truncated_1xH200", **meta, "gpus": result["gpus"], "error": result["error"],
               "flags": flags, "draft": a.draft, "note": a.note, "load_s": status.get("load_s"),
               "capture_s": status.get("capture_s"),
               "graph_nodes": {k: v for k, v in (status.get("graph_nodes") or {}).items() if k.startswith("decode")},
               **_bench_summary(bench), "artifact": os.path.relpath(path, ROOT)}
        ledger.append(RUN, STREAM, rec)
        print(json.dumps({k: v for k, v in rec.items() if k != "graph_nodes"}, indent=1, default=str)[:6000])
        print(json.dumps(rec.get("graph_nodes"), default=str)[:1500])
        if status.get("traceback"):
            print(status["traceback"][-5000:])
    elif a.cmd == "bench4":
        flags = _flags(a.flags)
        tag = f"{stamp}-b4"
        rows = None if a.rows in ("", "all") else [int(x) for x in a.rows.split(",")]
        oracle = a.oracle if a.rows else None
        result, meta = _run(M.bench4, tag, flags, a.draft, a.tokens, oracle_rel=oracle, parity_rows=rows,
                            gpus=4, label=f"lane-m-bench4-{tag}")
        path = _save(f"bench4_{tag}.json", {**meta, **result})
        ranks = result.get("ranks") or {}
        rec = {"kind": "decode_bench_full_4xH200", **meta, "gpus": result.get("gpus"), "ok": result.get("ok"),
               "errors": result.get("errors"), "flags": flags, "draft": a.draft, "note": a.note,
               "parity_rows": a.rows, "parity": result.get("parity"),
               "per_rank": {r: _bench_summary(s.get("bench")) for r, s in ranks.items()},
               "graph_nodes_rank0": {k: v for k, v in ((ranks.get(0) or ranks.get("0") or {}).get("graph_nodes")
                                                       or {}).items() if k.startswith("decode")},
               "startup": {r: {"load_s": s.get("load_s"), "capture_s": s.get("capture_s")} for r, s in ranks.items()},
               "artifact": os.path.relpath(path, ROOT)}
        ledger.append(RUN, STREAM, rec)
        print(json.dumps(rec, indent=1, default=str)[:8000])
        for r, tb in (result.get("tracebacks") or {}).items():
            print(f"--- rank {r} ---\n{tb[-4000:]}")
    elif a.cmd == "optests":
        tag = f"{stamp}-ot"
        result, meta = _run(M.optests, a.k, tag, a.files.split(","), gpus=1, label=f"lane-m-optests-{tag}")
        path = _save(f"optests_{tag}.json", {**meta, **result})
        ledger.append(RUN, STREAM, {"kind": "op_tests", **meta, "rc": result["rc"], "gpus": result["gpus"],
                                    "selector": a.k, "files": a.files, "report": result["report"],
                                    "artifact": os.path.relpath(path, ROOT)})
        print(result["tail"][-6000:])
        print("rc", result["rc"], "gpus", result["gpus"], meta)


if __name__ == "__main__":
    main()
