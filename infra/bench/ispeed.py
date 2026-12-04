"""python -m infra.bench.ispeed ours|vllm|vllm-both|vllm-profile|vllm-target PLAN.json   (one H200 through arc.gpu_lease; record in runs/bench-1203)"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from infra.bench.launch import commit_of, session  # noqa: E402


def main() -> None:
    who, plan = sys.argv[1], json.load(open(sys.argv[2]))
    if who == "ours":
        from infra.bench import ispeed_app as A
    else:
        from infra.bench import ispeed_vllm as A
    tag = f"ispeed-{who}-{Path(sys.argv[2]).stem}-{time.strftime('%m%d-%H%M%S')}"
    info = {"commit": commit_of(ROOT), "plan": plan}
    if who == "ours":
        session(A.app, A.ours, (tag, plan["configs"]), 1, tag, info)
    elif who == "vllm-target":
        session(A.app, A.vllm_target, (tag, plan["loads"], plan["stop"], plan["users"]), 1, tag, info)
    elif who == "vllm-profile":
        session(A.app, A.vllm_profile, (tag, plan["stop"], plan["users"], plan["modes"]), 1, tag, info)
    elif who == "vllm-both":
        session(A.app, A.vllm_both, (tag, plan["loads"], plan["stop"], plan.get("order", [False, True])), 1, tag, info)
    else:
        session(A.app, A.vllm, (tag, plan["loads"], plan["drafter"], plan["stop"], plan.get("max_seqs", 64),
                                plan.get("prefix", False), plan.get("args"), plan.get("env")), 1, tag, info)


if __name__ == "__main__":
    main()
