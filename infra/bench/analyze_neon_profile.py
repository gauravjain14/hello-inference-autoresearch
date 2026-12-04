"""Analyze a Neon DeepSeek-V4.1-Flash 4xH200 profile JSON and compare vs frozen-1203 and InferenceX vLLM."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
GROUPS = json.loads((ROOT / "arc" / "profile_groups.json").read_text())["groups"]

# InferenceX published DeepSeek-V4.1-Flash 4x H200 TP4 targets (AL = 3.51)
VLLM_TARGET = {
    1: {"tok_s_gpu": 5635, "user_p90": 312.5, "ttft_p90": 0.56},
    2: {"tok_s_gpu": 5969, "user_p90": 268.1, "ttft_p90": 0.58},
    4: {"tok_s_gpu": 8305, "user_p90": 243.9, "ttft_p90": 0.57},
    8: {"tok_s_gpu": 14510, "user_p90": 182.2, "ttft_p90": 0.55},
    16: {"tok_s_gpu": 26463, "user_p90": 114.3, "ttft_p90": 0.72},
}
FORCED_AL = 3.51


def classify(kernel_name: str) -> str:
    for g in GROUPS:
        if re.search(g["pattern"], kernel_name):
            return g["name"]
    if "allreduce" in kernel_name.lower() or "lamport" in kernel_name.lower() or "mnnvl" in kernel_name.lower():
        return "messages between GPUs (MNNVL/NVLink)"
    return "other"


def summarize_kernels(kernels: list[dict]) -> list[tuple[str, float, float]]:
    by: dict[str, list[float]] = {}
    for k in kernels or []:
        if k.get("name") == "other":
            g = "other"
        else:
            g = classify(k.get("name", ""))
        acc = by.setdefault(g, [0.0, 0.0])
        acc[0] += float(k.get("us_per_step", 0.0)) / 1000.0
        acc[1] += float(k.get("calls", 0.0))
    return sorted(((g, round(v[0], 3), round(v[1], 1)) for g, v in by.items()), key=lambda x: -x[1])


def main() -> int:
    if len(sys.argv) < 2:
        print("usage: analyze_neon_profile.py <runs/neon-dsv41/...json>")
        return 2
    path = Path(sys.argv[1])
    data = json.loads(path.read_text())
    res = data.get("result") or {}
    step = res.get("step") or {}

    print(f"=== {data.get('tag')} ({data.get('setting')}) ===")
    print(f"app_id={data.get('app_id')} ready_s={res.get('ready_s')} load_s={res.get('load_s')} capture_s={res.get('capture_s')}")
    if data.get("error") or res.get("error"):
        print(f"ERROR: {data.get('error') or res.get('error')}")
        if res.get("traceback"):
            print(res["traceback"][-2500:])
        return 1

    print("\n--- DECODE REGIMES (@100k context, AL=3.51 implied peak tok/s/user) ---")
    print(f"{'Users':>5} {'Wall ms':>8} {'Busy ms':>8} {'Gap ms':>7} {'Implied u/s':>11} {'vLLM p90':>9} {'Ratio':>6} {'Implied GPU':>11}")
    for r in step.get("regimes") or []:
        b = r.get("batch")
        w = r.get("wall_ms")
        if not w:
            print(f"{str(b):>5} ERROR: {r.get('error')}")
            continue
        busy = r.get("gpu_busy_ms", 0.0)
        gap = r.get("host_gap_ms", 0.0)
        u_tok_s = (FORCED_AL * 1000.0) / w
        gpu_tok_s = (b * FORCED_AL * 1000.0) / (w * 4.0)
        tgt = VLLM_TARGET.get(b, {})
        v_u = tgt.get("user_p90", 0.0)
        ratio = u_tok_s / v_u if v_u else 0.0
        print(f"{b:5d} {w:8.2f} {busy:8.2f} {gap:7.2f} {u_tok_s:11.1f} {v_u:9.1f} {ratio:5.2f}x {gpu_tok_s:11.0f}")

    print("\n--- PREFILL REGIMES ---")
    prefills = []
    if isinstance(step.get("prefill"), dict):
        prefills.append(step["prefill"])
    prefills.extend(step.get("prefills") or [])
    for p in prefills:
        name = p.get("name") or f"prefill-{p.get('tokens')}tok-shallow"
        w = p.get("wall_ms")
        tok = p.get("tokens", 4096)
        tps_gpu = (tok * 1000.0 / w / 4.0) if w else 0.0
        print(f"  {name:30s}: wall={w} ms  busy={p.get('gpu_busy_ms')} ms  ({tps_gpu:,.0f} tok/s/GPU)  err={p.get('error')}")
    if step.get("prefill_errors"):
        print("  PREFILL ERRORS:", step["prefill_errors"])

    print("\n--- KERNEL GROUP BREAKDOWN (ms/step) ---")
    for r in (step.get("regimes") or []) + prefills:
        if not r.get("kernels"):
            continue
        label = r.get("name") or (f"decode b{r['batch']} @{r.get('context_tokens', 0)//1000}k" if "batch" in r else "prefill-shallow")
        print(f"\n[{label}] wall={r.get('wall_ms')} ms, busy={r.get('gpu_busy_ms')} ms:")
        for grp, ms, calls in summarize_kernels(r["kernels"]):
            if ms >= 0.05:
                print(f"  {ms:7.3f} ms  ({calls:6.1f} calls)  {grp}")
        print("  Top 10 raw kernels:")
        for k in r["kernels"][:10]:
            print(f"    {k['us_per_step']/1000:7.3f} ms  ({k['calls']:6.1f} calls)  {k['name'][:110]}")

    if step.get("comm") and isinstance(step["comm"].get("by_regime"), dict):
        print("\n--- COMM ACCOUNTING (4x H200) ---")
        for reg, info in step["comm"]["by_regime"].items():
            if "error" in info:
                print(f"  {reg}: ERROR {info['error']}")
                continue
            print(f"  {reg}: {json.dumps({k: v for k, v in info.items() if k in ('total_ms', 'transfer_ms', 'skew_ms', 'exposed_ms', 'hidden_ms', 'collectives')})}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
