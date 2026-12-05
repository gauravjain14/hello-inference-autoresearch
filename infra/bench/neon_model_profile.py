"""Model-agnostic Neon CUPTI profiler for any Resin-registered HuggingFace model on Modal.

Runs on isolated Modal apps (`neon-arc-model-profile-*`), saves full CUPTI decode/prefill step
profiles under `runs/neon-models/<org__model>/`, and immediately feeds `arc.forge_megakernel`
and `arc.autonomous_forge loop` with zero model-specific hardcoding.

Usage:
    python -m infra.bench.neon_model_profile --model openai/gpt-oss-20b --gpu H200 --count 1
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def main() -> int:
    ap = argparse.ArgumentParser(description="Generic Resin CUPTI step profiler for any supported HF model")
    ap.add_argument("--model", required=True, help="HuggingFace repo ID (e.g. openai/gpt-oss-20b)")
    ap.add_argument("--gpu", default="H200")
    ap.add_argument("--count", type=int, default=1)
    ap.add_argument("--decode", default="1:4096,2:4096,4:4096,8:4096,16:4096")
    ap.add_argument("--prefill-depths", default="4096,16384")
    ap.add_argument("--env", action="append", default=[], help="extra KEY=VAL env overrides")
    ap.add_argument("--setting", default="v0-baseline")
    ap.add_argument("--timeout", type=int, default=2400)
    args = ap.parse_args()

    from infra.launcher import registry

    runner = registry.resin_runner(args.model, args.gpu, args.count)
    if not runner.get("supported"):
        raise SystemExit(f"Unsupported model/hardware: {runner}")

    slug = args.model.replace("/", "__").replace(" ", "_")
    short = args.model.split("/")[-1].lower().replace("_", "-")[:24]
    stamp = time.strftime("%m%d-%H%M%S")
    tag = f"{args.setting}-profile-{stamp}"
    app_name = f"neon-arc-model-profile-{short}"

    os.environ.update(
        ARC_JOB_APP=app_name,
        ARC_JOB_GPU=f"{args.gpu}:{args.count}",
        ARC_JOB_TIMEOUT=str(args.timeout),
        ARC_JOB_FAMILY=str(runner["family"]),
        ARC_RESIN_SRC=str(ROOT),
    )

    from arc import ledger, remote_end
    from arc.gpu_lease import gpu_lease
    from infra.launcher import detached, resin_app

    extra_env: dict[str, str] = {}
    for kv in args.env:
        if "=" in kv:
            k, v = kv.split("=", 1)
            extra_env[k.strip()] = v.strip()

    topology = dict(runner.get("topology") or {"world_size": args.count, "attn_dp": 1, "attn_tp": args.count, "ep": args.count, "cp": 1})
    preset = dict(runner.get("engine") or {"max_batch": 32, "chunk": 4096, "gmu": 0.85})
    ctx = int(runner.get("context_length") or 32768)
    overrides = {**preset, "context": ctx, "env": extra_env}
    step_decode = [[int(p.split(":")[0]), int(p.split(":")[1])] for p in args.decode.split(",") if p.strip()]
    step_prefill_depths = [int(x) for x in args.prefill_depths.split(",") if x.strip()]

    out_dir = ledger.ROOT / "runs" / "neon-models" / slug
    out_dir.mkdir(parents=True, exist_ok=True)
    record_file = out_dir / f"{tag}.apps.jsonl"
    out_json = out_dir / f"{tag}.json"
    rec: dict = {
        "tag": tag,
        "model": args.model,
        "setting": args.setting,
        "gpu": args.gpu,
        "count": args.count,
        "family": runner["family"],
        "topology": topology,
        "overrides": overrides,
        "step_decode": step_decode,
        "started_at": time.strftime("%F %T"),
    }
    out_json.write_text(json.dumps(rec, indent=1))

    fn_args = (
        runner["name"], args.model, runner["revision"], ctx,
        {}, {}, [], 0, "fast", {"kind": "fixed"}, None, 1e-5, overrides,
    )
    fn_kwargs = {
        "profile": True,
        "ref_accuracy": None,
        "diagnostic": False,
        "run_id": tag,
        "topology": topology,
        "preset": preset,
        "fresh_per_load": False,
        "step_decode": step_decode,
        "step_prefill_depths": step_prefill_depths,
    }

    def started(app_id: str, call_id: str) -> None:
        rec.update(app_id=app_id, call_id=call_id)
        out_json.write_text(json.dumps(rec, indent=1))

    label = f"neon-model-{short}-{tag}"
    with gpu_lease(args.count, label, wait_s=3600, poll_s=10) as lease_id:
        remote_end.keep(lease_id, args.count, label, resin_app.app.name, record_file, None)
        try:
            res = detached.call(resin_app.app, resin_app.resin, fn_args, fn_kwargs, record_file, on_call=started, heartbeat=False)
        except BaseException as exc:  # noqa: BLE001
            res, rec["error"] = {}, f"{type(exc).__name__}: {exc}"[:4000]
        rec["ended_at"] = time.strftime("%F %T")

    res.pop("files", None)
    rec["result"] = res
    out_json.write_text(json.dumps(rec, indent=1, default=str))
    summary = {
        "tag": tag,
        "model": args.model,
        "app_id": rec.get("app_id"),
        "error": rec.get("error") or res.get("error"),
        "ready_s": res.get("ready_s"),
        "decode": [
            {k: r.get(k) for k in ("batch", "context_tokens", "wall_ms", "gpu_busy_ms", "host_gap_ms", "error")}
            for r in ((res.get("step") or {}).get("regimes") or [])
        ],
        "out": str(out_json),
    }
    print(json.dumps(summary, indent=1), flush=True)
    return 0 if not summary["error"] else 1


if __name__ == "__main__":
    from infra.launcher import snapshot
    snapshot.run_from_snapshot("infra.bench.neon_model_profile", sys.argv[1:], ROOT, os.environ.get("ARC_DIRTY_REASON"),
                               exclude=["runs/**", "state/**", "worktrees/**", "app/**"])
    raise SystemExit(main())
