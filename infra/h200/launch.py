"""Lane A launcher for the `arc-resin-h200` app. Every GPU function runs inside a local GPU lease (5-GPU cap) and
every run is appended to the dsv41-h200 ledger (stream `lane_a`).

  python -m infra.h200.launch check                 # CPU: build the image, import every kernel library
  python -m infra.h200.launch optests [-k EXPR]     # 1x H200: Hopper stand-in op tests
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
from infra.h200 import resin_app  # noqa: E402

RUN = "dsv41-h200"
STREAM = "lane_a"
OUT = os.path.join(ROOT, "runs", RUN, "artifacts", "lane_a")


def _commit() -> str:
    sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout
    dirty = subprocess.run(["git", "status", "--porcelain", "engine/resin", "infra/h200"], cwd=ROOT,
                           capture_output=True, text=True).stdout.strip()
    out = sha.strip() + ("+dirty" if dirty else "")
    engine = os.environ.get("ARC_ENGINE_ROOT")
    if engine:  # gating a lane worktree: record its branch and commit too
        lane = subprocess.run(["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=engine, capture_output=True,
                              text=True).stdout.strip()
        lsha = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=engine, capture_output=True,
                              text=True).stdout.strip()
        ldirty = subprocess.run(["git", "status", "--porcelain", "."], cwd=engine, capture_output=True,
                                text=True).stdout.strip()
        out += f" engine={lane}@{lsha}{'+dirty' if ldirty else ''}"
    return out


def _save(name: str, payload: dict) -> str:
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, name)
    with open(path, "w") as f:
        json.dump(payload, f, indent=1, default=str)
    return path


def _run(fn, *args, gpus: int, label: str, wait_s: float = 3600, **kwargs):
    commit = _commit()
    t = time.time()
    if gpus:
        # One atomic lease for all GPUs (infra.h200.lease.lease_whole): hold nothing until the whole job fits, so a
        # waiting 4-GPU job never sits on idle partial leases (2026-12-02 02:16); 1-GPU loops keep priority.
        from infra.h200.lease import lease_whole

        with lease_whole(gpus, label, wait_s=wait_s):
            commit = _commit()  # the code that actually ships is what is committed when the lease is granted
            with modal.enable_output(), resin_app.app.run() as running:
                app_id = running.app_id
                result = fn.remote(*args, **kwargs)
    else:
        with modal.enable_output(), resin_app.app.run() as running:
            app_id = running.app_id
            result = fn.remote(*args, **kwargs)
    return result, {"commit": commit, "app_id": app_id, "minutes": round((time.time() - t) / 60, 2)}


def _env(flags: str) -> dict:
    """KEY=VALUE,... -> dict (the --env variant flags every rank inherits)."""
    return dict(kv.split("=", 1) for kv in flags.split(",") if kv)


def run_mode(duration_s: int) -> str:
    """The label of a load: official is InferenceX's 3,600 s load, fast its 1,200 s one."""
    return "official (3600 s, 10 warmup/lane)" if duration_s >= 3600 else f"fast ({duration_s} s, 1 warmup/lane)"


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("check")
    p = sub.add_parser("optests")
    p.add_argument("-k", default="")
    p.add_argument("--suite", default="gpu", choices=["gpu", "cpu", "cargo"])
    p = sub.add_parser("smoke")
    p.add_argument("--decode-graph", default="full")
    p.add_argument("--prompts", type=int, default=3)
    p.add_argument("--census", action="store_true")
    sub.add_parser("lmeval-selftest")
    sub.add_parser("agentx-preflight")
    p = sub.add_parser("timeline")
    p.add_argument("--configs", default="1:100000,4:100000,16:100000",
                   help="active requests:context,... ('' = none); AgentX c16 keeps ~4 requests in flight")
    p.add_argument("--fidelity-tag", default="", help="vLLM fidelity run to score against (lane_a/fidelity/vllm/TAG)")
    p.add_argument("--env", default="", help="KEY=VALUE,... set in every rank (numerics variants)")
    p.add_argument("--no-tap", action="store_true", help="inference-observe off (default on: non-scored run)")
    p.add_argument("--swa-replay", default="off", choices=["off", "compact", "mask"])
    p.add_argument("--swa-replay-tokens", type=int, default=140)
    p.add_argument("--draft", type=int, default=5,
                   help="DSpark draft tokens (Resin needs replay tokens >= 128 + draft + 1; 0 allows vLLM's 128)")
    p = sub.add_parser("agentx")
    p.add_argument("--concs", default="1,16,64,128")
    p.add_argument("--duration", type=int, default=1200)
    p.add_argument("--draft", type=int, default=5)
    p.add_argument("--al", type=float, default=3.51)
    p.add_argument("--max-batch", type=int, default=64)
    p.add_argument("--context", type=int, default=1048576)
    p.add_argument("--swa-replay", default="off", choices=["off", "compact", "mask"])
    p.add_argument("--swa-replay-tokens", type=int, default=140)
    p.add_argument("--max-batch-tokens", type=int, default=0, help="scheduler tokens per step (0 = max_batch x chunk)")
    p.add_argument("--host-cache-gb", type=float, default=0.0, help="host-DRAM prefix tier per DP rank (GiB; 0 = off)")
    p.add_argument("--host-cache-policy", default="write_through", choices=["write_through", "write_through_selective"])
    p.add_argument("--checkpoint-interval", type=int, default=0, help="prefix_cache_checkpoint_interval (tokens)")
    p.add_argument("--env", default="", help="KEY=VALUE,... set in every rank (a measured variant, e.g. ARC_HOPPER_INDEXER=vllm)")
    p.add_argument("--diagnostic", action="store_true",
                   help="inference-observe tap + expert counter + io proxy on; points recorded as diagnostics only")
    p = sub.add_parser("reference")
    p.add_argument("--vllm-tag", default="fid1-k64")
    p.add_argument("--max-len", type=int, default=1024)
    p.add_argument("--ours", default="", help="arc-results path of a fidelity_ours dir to score against the reference")
    p = sub.add_parser("full")
    p.add_argument("--oracle", default="vllm_ref/20261201-200057-oracle-c1/oracle.json")
    p.add_argument("--rows", default="", help="comma-separated oracle row indices (default: all)")
    p.add_argument("--gsm8k-limit", type=int, default=0, help="0 = full test set, -1 = skip")
    p.add_argument("--gsm8k-conc", type=int, default=64)
    p.add_argument("--draft", type=int, default=5)
    p.add_argument("--max-batch", type=int, default=32)
    p.add_argument("--context", type=int, default=131072)
    p.add_argument("--fidelity-tag", default="", help="also score KL vs this vLLM reference (lane_a/fidelity/vllm/TAG)")
    p.add_argument("--full-swa-replay", default="off", choices=["off", "compact", "mask"])
    p.add_argument("--full-swa-replay-tokens", type=int, default=140)
    p.add_argument("--full-max-batch-tokens", type=int, default=0)
    p.add_argument("--env", default="", help="KEY=VALUE,... set in every rank (a measured variant, e.g. ARC_HOPPER_INDEXER=vllm)")
    a = ap.parse_args()
    stamp = time.strftime("%Y%m%d-%H%M%S")
    if a.cmd == "check":
        result, meta = _run(resin_app.check_image, gpus=0, label="lane_a-check")
        path = _save(f"check_image_{stamp}.json", {**meta, **result})
        ledger.append(RUN, STREAM, {"kind": "image_build_check", **meta, "imports": result["imports"],
                                    "versions": result["versions"], "revs": result["revs"],
                                    "markers": {k: v for k, v in result["markers"].items() if k.endswith("failed")},
                                    "artifact": os.path.relpath(path, ROOT)})
        print(json.dumps({k: result[k] for k in ("imports", "versions", "lm_eval", "nvcc")}, indent=1))
        for k, v in result["markers"].items():
            if isinstance(v, dict):
                print("==", k, "\n".join(v["errors"][:40]), "\n-- tail --\n", v["tail"][-1500:])
            else:
                print("==", k, v)
    elif a.cmd == "optests":
        tag = f"{stamp}{'-' + a.suite if a.suite != 'gpu' else ''}{'-' + a.k.replace(' ', '_').replace(':', '_')[:40] if a.k else ''}"
        result, meta = _run(resin_app.op_tests, a.k, tag, a.suite, gpus=1, label=f"lane_a-optests-{tag}")
        path = _save(f"optests_{tag}.json", {**meta, **result})
        ledger.append(RUN, STREAM, {"kind": "op_tests", **meta, "rc": result["rc"], "gpus": result["gpus"],
                                    "selector": a.k, "suite": a.suite, "report": result["report"],
                                    "artifact": os.path.relpath(path, ROOT)})
        print(result["tail"][-5000:])
        for row in result["report"]:
            print(json.dumps(row))
        print("rc", result["rc"], "gpus", result["gpus"], meta)
    elif a.cmd == "smoke":
        tag = f"{stamp}-{a.decode_graph}"
        tag += "-census" if a.census else ""
        result, meta = _run(resin_app.smoke, tag, a.decode_graph, a.prompts, None, a.census, gpus=1,
                            label=f"lane_a-smoke-{tag}")
        path = _save(f"smoke_{tag}.json", {**meta, **result})
        status = result.get("status", {})
        ledger.append(RUN, STREAM, {"kind": "smoke_truncated_1gpu", **meta, "gpus": result["gpus"],
                                    "error": result["error"], "smoke": status.get("smoke"),
                                    "load_s": status.get("load_s"), "capture_s": status.get("capture_s"),
                                    "cache_plan": status.get("cache_plan"), "graph_nodes": status.get("graph_nodes"),
                                    "prefill_profile": status.get("prefill_profile"),
                                    "artifact": os.path.relpath(path, ROOT)})
        print(json.dumps({k: v for k, v in status.items() if k != "traceback"}, indent=1, default=str)[:6000])
        print(status.get("traceback", "")[-6000:])
        print("error", result["error"], "gpus", result["gpus"], meta)
    elif a.cmd == "agentx":
        tag = f"{stamp}-agentx" + ("-diag" if a.diagnostic else "")
        concs = [int(x) for x in a.concs.split(",") if x]  # "" = startup checks only (e.g. the host-tier check)
        result, meta = _run(resin_app.agentx, tag, concs, a.duration, a.draft, a.al, a.max_batch, a.context,
                            None, "vllm_ref/20261201-200057-oracle-c1/oracle.json", a.diagnostic,
                            a.swa_replay, a.swa_replay_tokens, a.max_batch_tokens, a.host_cache_gb,
                            a.host_cache_policy, a.checkpoint_interval,
                            env_overrides=_env(a.env), gpus=4, label=f"lane_a-agentx-{tag}", wait_s=5 * 3600)
        path = _save(f"agentx_{tag}.json", {**meta, **result})
        gpus = result.get("gpus")
        for pt in result.get("points") or []:
            if "tput_per_gpu" in pt and a.diagnostic:
                ledger.append(RUN, STREAM, {"kind": "agentx_diag_point", "engine": "arc-resin", **meta, "tag": tag,
                                            "conc": pt["conc"], "tput_per_gpu": pt["tput_per_gpu"],
                                            "p90_intvty": pt["p90_intvty"], "p90_ttft": pt["p90_ttft"],
                                            "tap": "on (step tap, expert counter, io proxy): not scored",
                                            "duration_s": pt.get("duration_s"), "gpus": gpus})
            elif "tput_per_gpu" in pt:
                ledger.append(RUN, "points", {
                    "kind": "agentx_point", "engine": "arc-resin", "commit": meta["commit"], "mode": run_mode(a.duration),
                    "conc": pt["conc"], "tput_per_gpu": pt["tput_per_gpu"], "p90_intvty": pt["p90_intvty"],
                    "p90_ttft": pt["p90_ttft"], "gpus": gpus, "app_id": meta["app_id"], "tag": tag,
                    "spec": f"DSpark K={a.draft}, synthetic AL {a.al} (real drafts)", "tap": "off",
                    "settings": run_mode(a.duration) + ", semianalysis_cc_traces_weka_062126, ADP4/EP4, "
                                "session-affine DP routing, context 1M, prefill chunk 2048, "
                                f"swa_replay {a.swa_replay}" + (f" {a.swa_replay_tokens}" if a.swa_replay != "off" else "")
                                + f", max_batch_tokens {a.max_batch_tokens or 'default (max_batch x chunk)'}"
                                + (f", host prefix tier {a.host_cache_gb:g} GiB/rank ({a.host_cache_policy})"
                                   if a.host_cache_gb else "")
                                + (f", checkpoint interval {a.checkpoint_interval}" if a.checkpoint_interval else "")
                                + (f", env {a.env}" if a.env else ""),
                    "requests": pt.get("requests"), "errors": pt.get("errors"),
                    "prefix_cache": pt.get("prefix_cache")})
        ledger.append(RUN, STREAM, {"kind": "agentx_run", **meta, "gpus": gpus, "startup": result.get("startup"),
                                    "parity_sanity": result.get("parity_sanity"),
                                    "ignore_eos_check": result.get("ignore_eos_check"),
                                    "points": result.get("points"), "artifact": os.path.relpath(path, ROOT)})
        print(json.dumps({k: v for k, v in result.items() if k not in ("tracebacks", "config")}, indent=1,
                         default=str)[:9000])
        for r, tb in (result.get("tracebacks") or {}).items():
            print(f"--- rank {r} traceback ---\n{tb[-4000:]}")
        print(meta)
    elif a.cmd == "timeline":
        tag = f"{stamp}-timeline"
        configs = [[int(x) for x in c.split(":")] for c in a.configs.split(",")] if a.configs else []
        result, meta = _run(resin_app.timeline, tag, configs, a.draft, 3.51, 64, 1048576,
                            "vllm_ref/20261201-200057-oracle-c1/oracle.json", a.fidelity_tag or None,
                            dict(kv.split("=", 1) for kv in a.env.split(",") if kv), not a.no_tap,
                            a.swa_replay, a.swa_replay_tokens,
                            gpus=4, label=f"lane_a-timeline-{tag}", wait_s=6 * 3600)
        if result.get("fidelity"):
            ledger.append(RUN, STREAM, {"kind": "fidelity_gate", **meta, "gpus": result.get("gpus"),
                                        "vllm_tag": a.fidelity_tag, "env": a.env, "swa_replay": a.swa_replay,
                                        "swa_replay_tokens": a.swa_replay_tokens, "draft": a.draft,
                                        "report": result["fidelity"]})
        path = _save(f"timeline_{tag}.json", {**meta, **result})
        ledger.append(RUN, STREAM, {"kind": "time_accounting_timeline", **meta, "gpus": result.get("gpus"),
                                    "ok": result.get("ok"), "errors": result.get("errors"),
                                    "rank0": (result.get("ranks") or {}).get("0") or (result.get("ranks") or {}).get(0),
                                    "artifact": os.path.relpath(path, ROOT)})
        print(json.dumps({k: v for k, v in result.items() if k not in ("config",)}, indent=1, default=str)[:12000])
        print(meta)
    elif a.cmd == "reference":
        tag = f"{stamp}-reference"
        result, meta = _run(resin_app.reference, tag, a.vllm_tag, a.max_len, 1024, a.ours or None, gpus=4,
                            label=f"lane_a-reference-{tag}", wait_s=4 * 3600)
        path = _save(f"reference_{tag}.json", {**meta, **result})
        ledger.append(RUN, STREAM, {"kind": "fidelity_reference_math", **meta, "gpus": result.get("gpus"),
                                    "vllm_tag": a.vllm_tag, "rows": result.get("rows"), "kl": result.get("kl"),
                                    "errors": {r: v.get("error") for r, v in (result.get("ranks") or {}).items()
                                               if v.get("error")}, "artifact": os.path.relpath(path, ROOT)})
        print(json.dumps({k: v for k, v in result.items() if k != "ranks"}, indent=1, default=str)[:6000])
        for r, v in (result.get("ranks") or {}).items():
            if v.get("traceback"):
                print(f"--- rank {r} ---\n{v['traceback'][-3000:]}")
        print(meta)
    elif a.cmd == "agentx-preflight":
        result, meta = _run(resin_app.agentx_preflight, gpus=0, label="lane_a-agentx-preflight")
        print(json.dumps(result, indent=1)[:3000], meta)
    elif a.cmd == "lmeval-selftest":
        result, meta = _run(resin_app.lmeval_selftest, gpus=0, label="lane_a-lmeval-selftest")
        print(json.dumps(result, indent=1)[:4000], meta)
    elif a.cmd == "full":
        tag = f"{stamp}-full"
        rows = [int(x) for x in a.rows.split(",")] if a.rows else None
        limit = None if a.gsm8k_limit < 0 else a.gsm8k_limit
        result, meta = _run(resin_app.full, tag, a.oracle or None, rows, limit, a.gsm8k_conc, a.draft, a.max_batch,
                            a.context, 0, 70.0, True, a.fidelity_tag or None, 8192, a.full_swa_replay,
                            a.full_swa_replay_tokens, a.full_max_batch_tokens, env_overrides=_env(a.env), gpus=4,
                            label=f"lane_a-full-{tag}",
                            wait_s=6 * 3600)
        if result.get("fidelity"):
            ledger.append(RUN, STREAM, {"kind": "fidelity_gate", **meta, "gpus": result.get("gpus"),
                                        "vllm_tag": a.fidelity_tag, "env": a.env or os.environ.get("ARC_GATE_ENV", ""),
                                        "draft": a.draft, "source": "full run", "report": result["fidelity"]})
        path = _save(f"full_{tag}.json", {**meta, **result})
        ledger.append(RUN, STREAM, {"kind": "full_model_4xH200", **meta, "gpus": result.get("gpus"),
                                    "startup": result.get("startup"), "parity": result.get("parity"),
                                    "gsm8k": {k: v for k, v in (result.get("gsm8k") or {}).items()
                                              if k in ("rc", "minutes", "scores", "n_samples")},
                                    "gsm8k_probe100": {k: v for k, v in (result.get("gsm8k_probe100") or {}).items()
                                                       if k in ("rc", "minutes", "scores", "n_samples")},
                                    "gsm8k_projected_minutes": result.get("gsm8k_projected_minutes"),
                                    "http_ok": {k: (v[0] if isinstance(v, (list, tuple)) else None)
                                                for k, v in (result.get("http_checks") or {}).items()},
                                    "config": result.get("config"), "env": a.env, "minutes_total": result.get("minutes"),
                                    "artifact": os.path.relpath(path, ROOT)})
        print(json.dumps({k: v for k, v in result.items() if k not in ("http_checks", "tracebacks")}, indent=1,
                         default=str)[:8000])
        for r, tb in (result.get("tracebacks") or {}).items():
            print(f"--- rank {r} traceback ---\n{tb[-4000:]}")
        print(meta)


if __name__ == "__main__":
    main()
