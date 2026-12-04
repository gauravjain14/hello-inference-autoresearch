"""Inkling speed test, AgentX-style: our engine and vLLM nightly, 1x H200 each, the same settings where both have them.

  python -m infra.bench.speed ours | vllm

Same on both: 1, 4 and 16 users for 1,200 s each (InferenceX's fast settings), context 1,048,576, the published drafter
(DSpark, 7 tokens, probabilistic), prefix cache on, at most 32 requests running, memory share 0.90, 8,192 tokens per
prefill step on ours (vLLM keeps its own default). Uses the launcher's own job code (infra/launcher), unchanged.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
OUT = Path("/home/gaurav/Work/Compilers/autoresearch-claude/runs/bench-1203")
REPO, REV = "thinkingmachines/Inkling-2-Mini", "ed40e7da625f594fc9c4990f5f66be24873c22d7"
NIGHTLY = "vllm/vllm-openai:nightly@sha256:206f242402932fa9b6d1a9f8887a52f0ff591c9764ed6f06177ff211d8b5f02a"
CONC, SECONDS, CTX, BATCH = [1, 4, 16], 1200, 1_048_576, 32
DRAFTER = ["--speculative-config",
           '{"method":"dspark","num_speculative_tokens":7,"draft_sample_method":"probabilistic"}']


def main() -> None:
    who = sys.argv[1]
    tag = f"speed-inkling-{who}-{time.strftime('%m%d-%H%M%S')}"
    os.environ.update(ARC_JOB_GPU="H200:1", ARC_JOB_TIMEOUT="7200", ARC_JOB_APP=f"arc-bench-speed-{who}")
    if who == "vllm":
        os.environ["ARC_REF_IMAGE"] = NIGHTLY
        from infra.launcher import vllm_app as M
        fn, args = M.agentx, (REPO, REV, 1, CTX, CONC, SECONDS, "fast", {"kind": "agentx"}, None, DRAFTER)
        info = {"serve_args_extra": DRAFTER}
    else:
        from infra.launcher import resin_app as M
        over = {"max_batch": BATCH, "draft_tokens": 7}
        fn = M.resin
        args = ("inkling2-mini", REPO, REV, CTX, {}, {}, CONC, SECONDS, "fast", {"kind": "agentx"}, None, 1e-5, over, False)
        info = {"overrides": over}
    from arc import remote_end
    from arc.gpu_lease import gpu_lease
    from infra.bench.launch import commit_of
    from infra.launcher import detached
    OUT.mkdir(parents=True, exist_ok=True)
    rec = {"tag": tag, "commit": commit_of(ROOT), "conc": CONC, "seconds": SECONDS, "context": CTX, **info}
    record, label = OUT / f"{tag}.apps.jsonl", f"lane-bench-{tag}"

    def started(app_id: str, call_id: str) -> None:
        rec.update(app_id=app_id, call_id=call_id)
        (OUT / f"{tag}.json").write_text(json.dumps(rec, indent=1))
    with gpu_lease(1, label, wait_s=4 * 3600, poll_s=10) as lease_id:  # a detached app, as infra/bench/launch.py's
        remote_end.keep(lease_id, 1, label, M.app.name, record, None)
        rec["started_at"] = time.strftime("%F %T")
        try:
            res = detached.call(M.app, fn, args, {}, record, on_call=started, heartbeat=False)
        except BaseException as e:  # noqa: BLE001
            res, rec["error"] = {}, f"{type(e).__name__}: {e}"[:4000]
        rec["ended_at"] = time.strftime("%F %T")
    files = res.pop("files", {}) or {}
    keep = OUT / tag
    keep.mkdir(exist_ok=True)
    for name, data in files.items():
        if name.endswith(("profile_export.jsonl", "server.log", "worker.log", "harness.stderr")):
            (keep / name.replace("/", "__")).write_bytes(data)
    rec["result"] = res
    (OUT / f"{tag}.json").write_text(json.dumps(rec, indent=1, default=str))
    print(json.dumps({"tag": tag, "app": rec.get("app_id"), "error": rec.get("error") or res.get("error"),
                      "minutes": res.get("minutes")}, indent=1), flush=True)


if __name__ == "__main__":  # from a snapshot of the commit, never the live tree (infra/launcher/snapshot.py)
    from infra.launcher import snapshot
    snapshot.run_from_snapshot("infra.bench.speed", sys.argv[1:], ROOT, os.environ.get("ARC_DIRTY_REASON"),
                               engine=os.environ.get("ARC_RESIN_SRC") or None)
    main()
