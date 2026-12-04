"""Integration gate for lane K / lane M hand-offs (lane A owns `main`). One batched run per integration window.

  python -m infra.h200.gate --engine-root ../autoresearch-claude-gate-X/engine/resin --name batch1 \\
      [--steps optests,full,fidelity,agentx] [--variants "defaults=;exact=RESIN_M_FUSED_HC=0,RESIN_M_FUSED_GATE=0"]

Runs, in order, against the candidate engine tree (ARC_ENGINE_ROOT, image v2) with main's launcher, lease and ledger:
  1. optests   Hopper + lane M op tests (1x H200)
  2. full      oracle parity (vs vLLM and vLLM's own band) + HTTP checks + GSM8K (4x H200, tap on)
  3. fidelity  KL vs the vLLM reference passes (--vllm-tag), once per numerics variant (env flags), prompt scoring
               and decode path; the verdict keeps the variant closest to the reference
  4. agentx    AgentX fast points (--concs; scored, tap off)
Each step writes its normal ledger record; this script adds `gate_start` / `gate_done` with the verdicts and the KL
comparison. Merging to main is a separate, manual step that requires every step to pass.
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

from arc import ledger  # noqa: E402

PY = sys.executable


def _launch(args: list[str], env: dict, log: str) -> int:
    with open(log, "w") as handle:
        return subprocess.run([PY, "-m", *args], cwd=ROOT, env=env, stdout=handle, stderr=subprocess.STDOUT).returncode


def kl_summary(report: dict) -> dict:
    """The numbers the verdict compares: KL vs vLLM on prompt positions and on the decode path, and vLLM's floors."""
    ours = report.get("ours_vs_vllm") or {}
    decode = report.get("decode_ours_vs_vllm") or {}
    floor = next((v for k, v in report.items() if k.startswith("vllm_run_a_vs_")), {})
    dfloor = next((v for k, v in report.items() if k.startswith("decode_vllm_")), {})
    pick = lambda d: {k: d.get(k) for k in ("n", "mean", "p50", "p99", "max", "frac_below_1e-5")}  # noqa: E731
    return {"prompt_kl": pick((ours.get("kl") or {}).get("all") or {}),
            "decode_kl": pick(decode.get("kl") or {}), "decode_first_divergence": decode.get("first_divergence"),
            "top1": ours.get("top1_agreement"),
            "vllm_floor_prompt_kl": pick((floor.get("kl") or {}).get("all") or {}),
            "vllm_floor_decode_kl": pick(dfloor.get("kl") or {})}


def band_check(report: dict) -> dict:
    """Adopted gate part 1: KL(vLLM || ours) inside vLLM's own A/B band (mean and p99) per position class, and top-1
    agreement no lower than vLLM A vs B."""
    ours = report.get("ours_vs_vllm") or {}
    floor = next((v for k, v in report.items() if k.startswith("vllm_run_a_vs_")), {})
    dec, dfloor = report.get("decode_ours_vs_vllm") or {}, next(
        (v for k, v in report.items() if k.startswith("decode_vllm_")), {})
    classes = {"prompt": ((ours.get("kl") or {}).get("prompt"), (floor.get("kl") or {}).get("prompt")),
               "continuation": ((ours.get("kl") or {}).get("continuation"), (floor.get("kl") or {}).get("continuation")),
               "decode_path": (dec.get("kl"), dfloor.get("kl"))}
    out = {}
    for name, (mine, ref) in classes.items():
        if not mine or not ref or not mine.get("n"):
            out[name] = {"pass": None, "note": "missing"}
            continue
        ok = mine["mean"] <= ref["mean"] and mine["p99"] <= ref["p99"]
        out[name] = {"pass": bool(ok), "mean": mine["mean"], "band_mean": ref["mean"], "p99": mine["p99"],
                     "band_p99": ref["p99"]}
    t_ours, t_ref = ours.get("top1_agreement"), floor.get("top1_agreement")
    out["top1"] = {"pass": None if t_ours is None or t_ref is None else bool(t_ours >= t_ref), "ours": t_ours,
                   "band": t_ref}
    out["pass"] = all(v.get("pass") is not False for v in out.values() if isinstance(v, dict))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine-root", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--steps", default="optests,full,fidelity")
    ap.add_argument("--vllm-tag", default="fid1-k64")
    ap.add_argument("--variants", default="defaults=", help="name=ENV,...;name=ENV,... (fidelity runs)")
    ap.add_argument("--concs", default="16")
    a = ap.parse_args()
    engine = os.path.abspath(a.engine_root)
    env = {**os.environ, "ARC_ENGINE_ROOT": engine, "ARC_IMAGE": "v2"}
    stamp = time.strftime("%Y%m%d-%H%M%S")
    git = lambda *cmd: subprocess.run(["git", *cmd], cwd=engine, capture_output=True, text=True).stdout.strip()  # noqa
    branch, sha = git("rev-parse", "--abbrev-ref", "HEAD"), git("rev-parse", "--short", "HEAD")
    tag = f"gate-{a.name}-{stamp}"
    ledger.append("dsv41-h200", "lane_a", {"kind": "gate_start", "tag": tag, "branch": branch, "engine_commit": sha,
                                           "steps": a.steps, "variants": a.variants})
    verdicts, kl = {}, {}
    logs = os.path.join(ROOT, "logs")
    for step in a.steps.split(","):
        if step == "fidelity":
            for item in [v for v in a.variants.split(";") if v]:
                name, _, flags = item.partition("=")
                log = os.path.join(logs, f"gate_{a.name}_{stamp}_kl_{name}.log")
                before = len(ledger.read("dsv41-h200", "lane_a"))
                rc = _launch(["infra.h200.launch", "timeline", "--configs", "", "--fidelity-tag", a.vllm_tag,
                              "--env", flags], env, log)
                new = [r for r in ledger.read("dsv41-h200", "lane_a")[before:] if r.get("kind") == "fidelity_gate"]
                kl[name] = {"env": flags, "rc": rc, **(kl_summary(new[-1]["report"]) if new else {})}
                verdicts[f"kl_{name}"] = {"rc": rc, "log": os.path.relpath(log, ROOT)}
                print(name, json.dumps(kl[name])[:600], flush=True)
            continue
        log = os.path.join(logs, f"gate_{a.name}_{stamp}_{step}.log")
        args = {"optests": ["infra.h200.launch", "optests"], "full": ["infra.h200.launch", "full"],
                "agentx": ["infra.h200.launch", "agentx", "--concs", a.concs]}[step]
        rc = _launch(args, env, log)
        verdicts[step] = {"rc": rc, "log": os.path.relpath(log, ROOT)}
        print(step, verdicts[step], flush=True)
    closest = None
    scored = {n: v for n, v in kl.items() if (v.get("decode_kl") or {}).get("mean") is not None}
    if scored:  # decode path first (it is where the variants differ), prompt KL as the tie-break
        closest = min(scored, key=lambda n: (scored[n]["decode_kl"]["mean"], scored[n]["prompt_kl"].get("mean") or 0))
    ledger.append("dsv41-h200", "lane_a", {"kind": "gate_done", "tag": tag, "branch": branch, "engine_commit": sha,
                                           "verdicts": verdicts, "kl": kl, "closest_to_reference": closest,
                                           "note": "numbers are in the per-step ledger records; merge is manual"})
    print(json.dumps({"verdicts": verdicts, "closest_to_reference": closest}, indent=1))


if __name__ == "__main__":
    main()
