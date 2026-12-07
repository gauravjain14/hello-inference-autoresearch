"""Neon Phase 2 DeepSeek-V4.1-Flash 4x H200 profiler, quality gate, and AgentX runner.

Runs on our isolated Modal apps (`neon-arc-ds-*`), volumes (`neon-arc-results`, `neon-arc-kernels`),
and read-only shared `arc-hf-cache`, under `arc-neon/state/operator.json` (`gpu_cap: 4`).

Usage:
  # 1. Fast step profile at 1, 2, 4, 8, 16 users @100k + prefill chunks at 0k & 100k:
  python -m infra.bench.neon_ds_profile --setting neon-tp4-v1 --mode profile

  # 2. Fast AgentX preview (e.g. 600s at c16, c1):
  python -m infra.bench.neon_ds_profile --setting neon-tp4-v1 --mode agentx --conc 16,1 --duration 600

  # 3. Official fixed-benchmark AgentX (3600s, forced AL 3.51, fresh server per load):
  python -m infra.bench.neon_ds_profile --setting neon-tp4-v1 --mode agentx --conc 16,1,8,4,2 --duration 3600 --fresh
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

REPO = "deepseek-ai/DeepSeek-V4.1-Flash"
REV = "314113f8a7dadb388215396ba5fbee2c610a04d6"
MODEL_KEY = "deepseek-v41-hopper"
FORCED_AL = 3.51  # InferenceX published DeepSeek-V4.1-Flash 4x H200 AgentX acceptance length


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--setting", required=True, help="named setting in infra/launcher/deepseek_v41.json")
    ap.add_argument("--mode", choices=("profile", "agentx", "gsm8k"), default="profile")
    ap.add_argument("--conc", default="16,1,8,4,2", help="comma-separated concurrencies for agentx mode")
    ap.add_argument("--duration", type=int, default=600, help="seconds per load for agentx mode")
    ap.add_argument("--fresh", action="store_true", help="fresh server per load (official InferenceX rule)")
    ap.add_argument("--decode", default="1:100000,2:100000,4:100000,8:100000,16:100000",
                    help="comma-separated users:context pairs for profile mode")
    ap.add_argument("--prefill-depths", default="32768,98304", help="comma-separated depths for prefill chunk profiling")
    ap.add_argument("--comm-windows", action="store_true", help="record per-GPU comm accounting in profile mode")
    ap.add_argument("--route-counts", action="store_true", help="attach rank-0 route counter (adds ~1.5ms rank-0 overhead)")
    ap.add_argument("--gsm-n", type=int, default=1319, help="number of GSM8K questions in gsm8k mode (default: full 1319)")
    ap.add_argument("--oracle", action="store_true", help="also run vLLM logprob oracle fidelity in gsm8k mode")
    ap.add_argument("--chunk", type=int, default=0, help="override preset prefill chunk size (0 = default 4096)")
    ap.add_argument("--timeout", type=int, default=7200)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    from infra.launcher import named_settings

    spec = named_settings.launch(REPO, "H200", 4, topology=None, name=args.setting, show=True)
    assert spec is not None
    data = named_settings.find(REPO, "H200", 4)
    raw_setting = data["settings"][args.setting]
    layout = raw_setting.get("layout") or {"attn_dp": 1, "attn_tp": 4, "cp": 1, "ep": 4}
    topology = {"world_size": 4, "attn_dp": 1, "attn_tp": 1, "cp": 1, "ep": 4, **layout}
    spec = named_settings.launch(REPO, "H200", 4, topology=topology, name=args.setting, show=True)

    stamp = time.strftime("%m%d-%H%M%S")
    tag = args.tag or f"{args.setting}-{args.mode}-{stamp}"
    app_name = f"neon-arc-ds-{args.mode}-{args.setting}"

    host_tier_gb = float(spec["engine"].get("prefix_cache_storage_gb") or 0)
    os.environ.update(
        ARC_JOB_APP=app_name,
        ARC_JOB_GPU="H200:4",
        ARC_JOB_TIMEOUT=str(args.timeout),
        ARC_JOB_FAMILY="deepseek_v41",
        ARC_JOB_HOST_TIER_GB=str(host_tier_gb),
        ARC_RESIN_SRC=str(ROOT),
    )

    from arc import ledger, remote_end
    from arc.gpu_lease import gpu_lease
    from infra.launcher import detached, resin_app

    preset = {"max_batch": 32, "chunk": args.chunk or 4096, "gmu": 0.85}
    overrides = {**spec["engine"], "env": spec["env"]}
    if args.chunk:
        overrides["chunk"] = args.chunk
        sched = dict(overrides.get("scheduler") or {})
        if sched.get("prefill_budget_while_decoding", 0) < args.chunk:
            sched["prefill_budget_while_decoding"] = args.chunk
            overrides["scheduler"] = sched
    ctx = int(overrides.get("context", 1_048_576))

    conc: list[int] = []
    step_decode = None
    step_prefill_depths = None
    do_profile = False
    gsm: dict = {}
    oracle_files: dict = {}
    ref_accuracy = None
    if args.mode == "profile":
        do_profile = True
        step_decode = [[int(p.split(":")[0]), int(p.split(":")[1])] for p in args.decode.split(",") if p.strip()]
        step_prefill_depths = [int(x) for x in args.prefill_depths.split(",") if x.strip()]
        ref_gsm = ledger.ROOT / "runs" / "fixedbench-deepseek-v4-1-flash-h200x4-1203" / "artifacts" / "reference" / "gsm8k.json"
        if ref_gsm.exists():
            raw_gsm = json.loads(ref_gsm.read_text())
            # 128 diverse real prompts (1 output token each, ~1 s) so text_pool has realistic MoE routing diversity
            n_seed = min(128, len(raw_gsm["prompt_ids"]))
            gsm = {
                "n": n_seed,
                "max_tokens": 1,
                "prompt_ids": raw_gsm["prompt_ids"][:n_seed],
                "golds": raw_gsm["golds"][:n_seed],
            }
    elif args.mode == "agentx":
        conc = [int(x) for x in args.conc.split(",") if x.strip()]
        overrides["synthetic_al"] = FORCED_AL
    elif args.mode == "gsm8k":
        # Quality gate uses REAL draft verification — NEVER forced AL!
        overrides.pop("synthetic_al", None)
        ref_dir = ledger.ROOT / "runs" / "fixedbench-deepseek-v4-1-flash-h200x4-1203" / "artifacts" / "reference"
        raw_gsm = json.loads((ref_dir / "gsm8k.json").read_text())
        n = min(args.gsm_n, len(raw_gsm["prompt_ids"]))
        gsm = {
            "n": n,
            "max_tokens": int(raw_gsm.get("max_tokens", 16384)),
            "prompt_ids": raw_gsm["prompt_ids"][:n],
            "golds": raw_gsm["golds"][:n],
            "ref_correct": raw_gsm["ref_correct"][:n],
        }
        ref_json = json.loads((ref_dir / "reference.json").read_text())
        ref_accuracy = ref_json.get("accuracy")
        if args.oracle:
            row_files = sorted((ref_dir / "oracle").glob("row*.npz"))
            if row_files:
                oracle_files["oracle.json"] = (ref_dir / "oracle.json").read_bytes()
                for fp in row_files:
                    oracle_files[f"oracle/{fp.name}"] = fp.read_bytes()

    out_dir = ledger.ROOT / "runs" / "neon-dsv41"
    out_dir.mkdir(parents=True, exist_ok=True)
    record_file = out_dir / f"{tag}.apps.jsonl"
    out_json = out_dir / f"{tag}.json"

    rec = {
        "tag": tag,
        "setting": args.setting,
        "mode": args.mode,
        "topology": topology,
        "overrides": overrides,
        "conc": conc,
        "duration_s": args.duration if conc else 0,
        "fresh_per_load": args.fresh,
        "step_decode": step_decode,
        "step_prefill_depths": step_prefill_depths,
        "started_at": time.strftime("%F %T"),
    }
    out_json.write_text(json.dumps(rec, indent=1))

    fn_args = (
        MODEL_KEY, REPO, REV, ctx,
        oracle_files,
        gsm,
        conc,
        args.duration,
        "official" if args.duration >= 3600 else "fast",
        {"kind": "agentx"},
        None,  # trace_text
        1e-5,  # threshold
        overrides,
    )
    fn_kwargs = {
        "profile": do_profile,
        "ref_accuracy": ref_accuracy,
        "diagnostic": False,
        "run_id": tag,
        "topology": topology,
        "preset": preset,
        "fresh_per_load": args.fresh,
        "step_decode": step_decode,
        "step_prefill_depths": step_prefill_depths,
        "comm_windows": bool(args.comm_windows and args.mode == "profile"),
        "route_counts": bool(args.route_counts and args.mode == "profile"),
    }

    def started(app_id: str, call_id: str) -> None:
        rec.update(app_id=app_id, call_id=call_id)
        out_json.write_text(json.dumps(rec, indent=1))

    label = f"neon-ds-{tag}"
    with gpu_lease(4, label, wait_s=4 * 3600, poll_s=10) as lease_id:
        remote_end.keep(lease_id, 4, label, resin_app.app.name, record_file, None)
        try:
            res = detached.call(resin_app.app, resin_app.resin, fn_args, fn_kwargs, record_file, on_call=started, heartbeat=False)
        except BaseException as exc:  # noqa: BLE001
            res, rec["error"] = {}, f"{type(exc).__name__}: {exc}"[:4000]
        rec["ended_at"] = time.strftime("%F %T")

    files = res.pop("files", {}) or {}
    art_dir = out_dir / tag
    art_dir.mkdir(exist_ok=True)
    for name, data_bytes in files.items():
        if isinstance(data_bytes, (bytes, bytearray)) and len(data_bytes) <= 5_000_000:
            (art_dir / name.replace("/", "__")).write_bytes(data_bytes)

    rec["result"] = res
    out_json.write_text(json.dumps(rec, indent=1, default=str))
    summary = {
        "tag": tag,
        "app_id": rec.get("app_id"),
        "error": rec.get("error") or res.get("error"),
        "minutes": res.get("minutes"),
        "ready_s": res.get("ready_s"),
        "accuracy": res.get("accuracy"),
        "fidelity": res.get("fidelity"),
        "points": res.get("points"),
        "step": {
            "decode": [
                {k: r.get(k) for k in ("batch", "context_tokens", "wall_ms", "gpu_busy_ms", "host_gap_ms", "tokens_per_step", "error")}
                for r in ((res.get("step") or {}).get("regimes") or [])
            ],
            "prefill": [
                {k: r.get(k) for k in ("name", "tokens", "depth", "wall_ms", "gpu_busy_ms", "error")}
                for r in ([res.get("step", {}).get("prefill")] + list((res.get("step") or {}).get("prefills") or []))
                if isinstance(r, dict)
            ],
            "prefill_errors": (res.get("step") or {}).get("prefill_errors"),
        },
        "out": str(out_json),
    }
    print(json.dumps(summary, indent=1), flush=True)
    return 0 if not summary["error"] else 1


if __name__ == "__main__":
    from infra.launcher import snapshot
    snapshot.run_from_snapshot("infra.bench.neon_ds_profile", sys.argv[1:], ROOT, os.environ.get("ARC_DIRTY_REASON"),
                               engine=os.environ.get("ARC_RESIN_SRC") or None)
    sys.exit(main())
