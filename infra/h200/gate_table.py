"""Before/after table for a batched integration gate, from the ledger (CPU only).

  python -m infra.h200.gate_table --since 2026-12-02T01:43 [--name batch1] [--md]

Reads lane_a records written by the gate's steps after --since: op_tests, full_model_4xH200 (parity, GSM8K),
fidelity_gate (one per KL variant: env / source), agentx points (stream `points`), plus the vLLM floor record.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(__file__))

from arc import ledger  # noqa: E402
from gate import band_check, kl_summary  # noqa: E402

BEFORE = {"agentx_c16": (1529.6, 0.93, 29.963), "agentx_c1": (3851.9, 76.8, 3.135), "gsm8k": 0.9682,
          "parity_prompt": (0.276, 0.894)}


def variant_name(rec: dict) -> str:
    env = rec.get("env") or ""
    engine = rec.get("engine") or rec.get("commit", "")
    if rec.get("source") == "full run":
        return "+M FP32 HC/router +K1 (defaults)"
    if "RESIN_M_FUSED_HC=0" in env:
        return "+M bit-exact subset (K1 off)"
    if "ARC_HOPPER_ATTN=flashmla" in env:
        return "+M FP32 HC/router (K1 off)"
    if "engine=" not in str(engine) and not env:
        return "stage-1 baseline (main)"
    return env or "defaults"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--since", required=True)
    ap.add_argument("--md", action="store_true")
    a = ap.parse_args()
    recs = [r for r in ledger.read("dsv41-h200", "lane_a") if r.get("t", "") >= a.since]
    points = [r for r in ledger.read("dsv41-h200", "points") if r.get("t", "") >= a.since and r.get("kind") == "agentx_point"]
    out = {"op_tests": [{"rc": r.get("rc"), "commit": r.get("commit")} for r in recs if r.get("kind") == "op_tests"],
           "full": [{"parity": r.get("parity"), "gsm8k": r.get("gsm8k"), "commit": r.get("commit")}
                    for r in recs if r.get("kind") == "full_model_4xH200"],
           "kl": {variant_name(r): {**kl_summary(r["report"]), "band": band_check(r["report"]), "commit": r.get("commit")}
                  for r in recs if r.get("kind") == "fidelity_gate"},
           "agentx": [{k: p.get(k) for k in ("conc", "tput_per_gpu", "p90_intvty", "p90_ttft", "commit")} for p in points]}
    if not a.md:
        print(json.dumps(out, indent=1, default=str))
        return
    lines = ["| metric | before (stage 1) | after |", "| --- | --- | --- |"]
    for p in out["agentx"]:
        b = BEFORE.get(f"agentx_c{p['conc']}")
        lines.append(f"| AgentX c{p['conc']} fast: tok/s/GPU / p90 tok/s/user / p90 TTFT | "
                     f"{b[0]:,} / {b[1]} / {b[2]} s | {p['tput_per_gpu']:,} / {p['p90_intvty']} / {p['p90_ttft']} s |"
                     if b else f"| AgentX c{p['conc']} | | {p} |")
    for f in out["full"]:
        g = (f.get("gsm8k") or {}).get("scores") or {}
        pr = f.get("parity") or {}
        lines.append(f"| GSM8K strict (full 1,319) | {BEFORE['gsm8k']} | {g.get('exact_match,strict-match')} |")
        lines.append(f"| parity vs oracle: prompt mean abs dlogprob / top-1 | {BEFORE['parity_prompt'][0]} / "
                     f"{BEFORE['parity_prompt'][1]} | {pr.get('prompt_mean_abs_dlogprob')} / "
                     f"{pr.get('prompt_top1_agreement')} |")
    for name, k in out["kl"].items():
        lines.append(f"| KL vs vLLM, {name}: prompt mean / decode-path mean; inside vLLM's A/B band | | "
                     f"{(k['prompt_kl'] or {}).get('mean')} / {(k['decode_kl'] or {}).get('mean')}; "
                     f"{'pass' if k['band'].get('pass') else 'FAIL'} |")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
