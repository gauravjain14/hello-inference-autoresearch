"""The merge gate's automatic stability step for isolated fixed-position failures (lead, 2026-12-02).

When the fixed-position check (decode_common.fixed_position_check) fails on a row through at most MAX_POSITIONS
isolated spike positions, the gate probes each (row, position) on the candidate engine with the prefill stability
tooling (pos33_app / pos33_probe / pos33_stability, from fix/prefill-pos33): base, repeat, causal (token replaced),
trunc and trunc8, shift (a second BOS), and the alternative attention paths. pos33_stability.self_disagreement gives,
per target, our own variants' KL against base at the focus position (max_self_kl).

Classification per target, no human in the loop:
  bistable    our engine disagrees with itself there by more than BISTABLE_FRACTION (1/2) of the spike (the
              candidate's KL at that position minus the accepted engine's), and by more than
              pos33_stability.BISTABLE_NATS (1 nat): the outcome depends on numerically equivalent inputs
  regression  otherwise (or the probe did not cover the target)
A fixed-position failure passes as "pass (bistable)" only if every failing row was probed and every probed position is
bistable; the bistable positions are reported separately. Diffuse row regressions (no isolated spike) are not probed
and keep the fail.
"""
from __future__ import annotations

MAX_POSITIONS = 3
BISTABLE_FRACTION = 0.5
BISTABLE_NATS = 1.0  # pos33_stability.BISTABLE_NATS


def _row_of_reason(reason: str) -> int:
    return int(reason.split("on row ", 1)[1].split(":")[0])


def failing_rows(fixed: dict) -> set[int]:
    rows = {_row_of_reason(r) for r in fixed.get("reasons", []) if r.startswith("row regression on row ")}
    return rows | {int(p["row"]) for p in fixed.get("positions") or [] if p.get("gating")}


def cases(fixed: dict) -> list[dict]:
    """Per failing row: its spike positions, and whether they are few enough to probe."""
    if fixed.get("verdict") != "fail":
        return []
    spikes: dict[int, list[dict]] = {}
    for p in fixed.get("positions") or []:
        spikes.setdefault(int(p["row"]), []).append(p)
    out = []
    for row in sorted(failing_rows(fixed)):
        found = sorted(spikes.get(row, []), key=lambda p: p["position"])
        if not found or len(found) > MAX_POSITIONS:
            out.append({"row": row, "positions": [p["position"] for p in found], "probe": False,
                        "reason": "no isolated spike" if not found else f"{len(found)} spikes > {MAX_POSITIONS}"})
        else:
            out.append({"row": row, "positions": [p["position"] for p in found], "probe": True,
                        "spike": {p["position"]: float(p["after"]) - float(p["before"]) for p in found}})
    return out


def targets(case_list: list[dict]) -> list[tuple[int, int]]:
    """(row, position) pairs for `pos33_app --targets row:pos,...`."""
    return [(c["row"], p) for c in case_list if c["probe"] for p in c["positions"]]


def classify(case_list: list[dict], summary: dict) -> list[dict]:
    """`summary`: pos33_stability.self_disagreement output (group "r{row}p{pos}" -> max_self_kl, worst_variant,
    variants, causal_prefix_bit_identical, ...)."""
    out = []
    for case in case_list:
        if not case["probe"]:
            out.append({"row": case["row"], "positions": case["positions"], "classification": "not probed",
                        "reason": case["reason"]})
            continue
        for pos in case["positions"]:
            entry = summary.get(f"r{case['row']}p{pos}")
            spike = case["spike"][pos]
            if entry is None:
                out.append({"row": case["row"], "position": pos, "spike": spike, "classification": "probe missing"})
                continue
            self_kl = float(entry.get("max_self_kl", 0.0))
            bistable = self_kl > BISTABLE_NATS and self_kl >= BISTABLE_FRACTION * spike
            out.append({"row": case["row"], "position": pos, "spike": spike, "max_self_kl": self_kl,
                        "worst_variant": entry.get("worst_variant"),
                        "causal_prefix_bit_identical": entry.get("causal_prefix_bit_identical"),
                        "classification": "bistable" if bistable else "regression"})
    return out


def apply(fixed: dict, classified: list[dict]) -> dict:
    if fixed.get("verdict") != "fail":
        return fixed
    probed_rows = {c["row"] for c in classified if c["classification"] in ("bistable", "regression")}
    bistable = [c for c in classified if c["classification"] == "bistable"]
    blocking = [c for c in classified if c["classification"] != "bistable"]
    ok = bool(bistable) and not blocking and failing_rows(fixed) <= probed_rows
    return {**fixed, "stability_probe": classified, "bistable_positions": [(c["row"], c["position"]) for c in bistable],
            "verdict": "pass (bistable)" if ok else "fail", "pass": ok}


def main() -> None:
    """Gate step: probe the candidate's isolated fixed-position failures and record the classification.

      python -m infra.h200.stability_probe --after-app <candidate fidelity app> --before-app <accepted engine's>
          [--engine-root <candidate engine/resin>] [--run]
    Without --run it only lists the targets. gate_verdict applies the latest record for the same pair."""
    import argparse
    import json
    import os
    import subprocess
    import sys
    import time

    here = os.path.dirname(os.path.abspath(__file__))
    root = os.path.abspath(os.path.join(here, "..", ".."))
    sys.path[:0] = [root, here]
    from arc import ledger
    from gate_verdict import STATE, fixed_positions_gate

    ap = argparse.ArgumentParser()
    ap.add_argument("--after-app", required=True)
    ap.add_argument("--before-app", required=True)
    ap.add_argument("--engine-root", default="", help="the candidate's engine/resin (ARC_ENGINE_ROOT)")
    ap.add_argument("--run", action="store_true", help="run the 4-GPU probe (pos33_app) on the candidate")
    ap.add_argument("--tag", default=time.strftime("%Y%m%d-%H%M%S"))
    a = ap.parse_args()
    lane = ledger.read("dsv41-h200", "lane_a")
    pick = lambda app: next(r for r in lane if r.get("kind") == "fidelity_gate" and r.get("app_id") == app)  # noqa: E731
    after, before = pick(a.after_app), pick(a.before_app)
    fixed = fixed_positions_gate(after, before)
    case_list = cases(fixed)
    record = {"kind": "stability_probe", "after_app": a.after_app, "before_app": a.before_app,
              "fixed_verdict": fixed.get("verdict"), "cases": [{k: v for k, v in c.items() if k != "spike"}
                                                                for c in case_list], "targets": targets(case_list)}
    print(json.dumps(record, indent=1, default=str))
    if not a.run or not record["targets"]:
        return
    vllm = after.get("vllm_tag") or "fid1-k64"
    out = os.path.join(root, "state", "stability", a.tag)
    env = {**os.environ, **({"ARC_ENGINE_ROOT": a.engine_root} if a.engine_root else {}), "ARC_IMAGE": "v2"}
    argv = [sys.executable, "-m", "infra.h200.pos33_app", "--tag", f"stab-{a.tag}", "--out", out,
            "--targets", ",".join(f"{r}:{p}" for r, p in record["targets"]),
            "--vllm-dir", os.path.join(STATE, "prompt", f"vllm-{vllm}-run_a")]
    rc = subprocess.run(argv, cwd=root, env=env).returncode
    report_path = os.path.join(out, f"report_stab-{a.tag}.json")
    report = json.load(open(report_path)) if os.path.exists(report_path) else {}
    record.update(rc=rc, probe_report=os.path.relpath(report_path, root),
                  classified=classify(case_list, report.get("stability") or {}))
    ledger.append("dsv41-h200", "lane_a", record)
    print(json.dumps(record["classified"], indent=1, default=str))


if __name__ == "__main__":
    main()
