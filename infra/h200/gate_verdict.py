"""Merge-gate verdict for a batched integration (PLAN.md Fidelity section, lead 2026-12-02 ~04:20), from the ledger.

  python -m infra.h200.gate_verdict --tag gate-batch3 --since 2026-12-02T09:45 --engine gate/batch3@ed7d307 \\
      --env "" --merged ... [--before-app <accepted full run>] [--before-c16-app ...] [--c16-match ...] [--write]

Rules: (a) no fidelity regression vs the last accepted engine on the same estimator (top-64 KL vs vLLM run A on rows
<= 8k tokens: prompt / continuation means and p99 within 10%; decode path on the positions both engines reach, judged
by a row-bootstrap interval of the ratio of means (decode_common.py, amended 2026-12-02); long rows: parity top-1
agreement), the vLLM A/B band reported as information; (b) GSM8K full set >= floor and within the last accepted engine's 95% CI; (c) one AgentX c16
fast point measured. Op tests from the gate's op-test record.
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

STATE = os.path.join(ROOT, "state", "decode_rows")
# Fixed anchor for drift (lead, 2026-12-02): stage 1's fidelity run on the same estimator. Per-gate relative checks can
# ratchet (each step passes on its own); the anchor check bounds the accumulated change.
ANCHOR_APP = "ap-8EX3AB65cQJSDi4VcEhHIx"
ARTIFACTS = os.path.join(ROOT, "runs", "dsv41-h200", "artifacts", "lane_a")

GSM8K_FLOOR = 0.90
BEFORE_APP = "ap-dQcKgwQRVGONdfkXfY5zgk"  # last accepted engine: gate batch 1 full run (main 22dad08), GSM8K 0.9689
BEFORE_C16_APP = "ap-4JowGeRjEURNxD8LkzrTHZ"  # merged main 026922b c16: 1,855 / 0.98 / 25.1 s
TOL = 1.10                                # "no regression": within 10% of the accepted engine's KL (vLLM's own
                                          # run-to-run spread on these rows is larger than that)


def classes(report: dict) -> dict:
    ours = report.get("ours_vs_vllm") or {}
    dec = report.get("decode_ours_vs_vllm") or {}
    kl = ours.get("kl") or {}
    return {"prompt": kl.get("prompt") or {}, "continuation": kl.get("continuation") or {},
            "decode_path": dec.get("kl") or {}, "top1": ours.get("top1_agreement")}


def _ours_remote(app_id: str) -> str | None:
    """arc-results path of a run's decode-path rows: the run's artifact is <kind>_<tag>.json, its rows are under
    lane_a/<kind>/<tag>/fidelity_ours."""
    import glob

    for path in sorted(glob.glob(os.path.join(ARTIFACTS, "*.json"))):
        name = os.path.basename(path)[:-5]
        kind, _, tag = name.partition("_")
        if kind in ("full", "timeline") and app_id in open(path).read(200_000):
            return f"lane_a/{kind}/{tag}/fidelity_ours"
    return None


STABILITY_IDS = ("v2_chat02_trunc", "v2_chat02_shift")  # fid2 rows that probe a known bistable position


def _excluded_rows(vllm: str) -> set[int]:
    """Reference rows kept out of the gate statistics: stability rows (variants of another row, not independent)."""
    import json as _json

    from decode_common import fetch

    local = fetch(f"lane_a/fidelity/vllm/{vllm}", os.path.join(STATE, f"vllm-{vllm}-meta"), "sequences.json")
    path = os.path.join(local, "sequences.json")
    if not os.path.exists(path):
        return set()
    return {int(s["index"]) for s in _json.load(open(path)) if str(s.get("id", "")).startswith(STABILITY_IDS)}


def decode_common_check(after: dict, before: dict, tol: float | None = None, override: str | None = None) -> dict:
    """The decode-path rule (decode_common.py) on the two runs' rows, fetched once from the volume into
    state/decode_rows. Only "pass" passes; "inconclusive" needs an explicit owner override; missing rows block."""
    from decode_common import compare, fetch, gate_check, load_ours
    from kl_report import load_rows

    remote = {"after": _ours_remote(after["app_id"]), "before": _ours_remote(before["app_id"])}
    if not all(remote.values()):
        return {"pass": False, "verdict": "missing rows", "reasons": [f"no decode-path rows: {remote}"],
                "remote": remote}
    vllm = after.get("vllm_tag") or "fid1-k64"
    ref = load_rows(fetch(f"lane_a/fidelity/vllm/{vllm}/gen_a", os.path.join(STATE, f"vllm-{vllm}-gen_a"),
                          "row*.npz"))
    for i in _excluded_rows(vllm):
        ref.pop(i, None)
    rows = {k: load_ours(fetch(v, os.path.join(STATE, v.split("/")[2]), "gen_row*.npz")) for k, v in remote.items()}
    out = compare(ref, rows["after"], rows["before"], **({"tol": tol} if tol is not None else {}))
    return {**gate_check(out, override), "remote": remote}


def fixed_positions_gate(after: dict, before: dict) -> dict:
    """Per-row KL on fixed (teacher-forced) positions, prompt + vLLM's continuation (decode_common.fixed_position_check):
    fails when any independent row's mean KL rises > 3x and by >= 0.05; position spikes are information."""
    import glob as _glob

    import numpy as np

    from decode_common import fetch, fixed_position_check
    from kl_report import load_rows

    remote = {"after": _ours_remote(after["app_id"]), "before": _ours_remote(before["app_id"])}
    if not all(remote.values()):
        return {"pass": False, "verdict": "missing rows", "reasons": [f"no prompt-scoring rows: {remote}"]}
    vllm = after.get("vllm_tag") or "fid1-k64"
    ref = load_rows(fetch(f"lane_a/fidelity/vllm/{vllm}/run_a", os.path.join(STATE, "prompt", f"vllm-{vllm}-run_a"),
                          "row*.npz"))
    gen = load_rows(fetch(f"lane_a/fidelity/vllm/{vllm}/gen_a", os.path.join(STATE, f"vllm-{vllm}-gen_a"),
                          "row*.npz"))
    for i in _excluded_rows(vllm):
        ref.pop(i, None)
        gen.pop(i, None)

    def ours(remote_dir):
        local = fetch(remote_dir, os.path.join(STATE, "prompt", remote_dir.split("/")[2]), "row*.npz")
        return {int(os.path.basename(f)[3:-4]): dict(np.load(f)) for f in _glob.glob(f"{local}/row*.npz")}

    out = fixed_position_check(ref, ours(remote["after"]), ours(remote["before"]), units_from=gen)
    out = {"pass": out["verdict"] == "pass", **out}
    # The automatic stability step (stability_probe.py): the latest probe record for this pair classifies isolated
    # failures; a failure made only of bistable positions passes and is reported separately.
    probe = next((r for r in reversed(ledger.read("dsv41-h200", "lane_a")) if r.get("kind") == "stability_probe"
                  and r.get("after_app") == after["app_id"] and r.get("before_app") == before["app_id"]
                  and r.get("classified") is not None), None)
    if probe is not None and out["verdict"] == "fail":
        from stability_probe import apply

        out = apply(out, probe["classified"])
    return out


def _gsm8k(full: dict | None) -> tuple[float | None, float | None]:
    g = ((full or {}).get("gsm8k") or {}).get("scores") or {}
    return g.get("exact_match,strict-match"), g.get("exact_match_stderr,strict-match")


def gsm8k_check(full: dict | None, before_full: dict | None) -> dict:
    """(b) GSM8K (lm-eval strict-match, evals/gsm8k.yaml): at or above the floor, and at or above the lower end of the
    last accepted engine's 95% CI."""
    score, _ = _gsm8k(full)
    b_score, b_err = _gsm8k(before_full)
    lo = hi = None
    if b_score is not None and b_err is not None:
        lo, hi = b_score - 1.96 * b_err, b_score + 1.96 * b_err
    return {"pass": score is not None and lo is not None and score >= GSM8K_FLOOR and lo <= score,
            "after": score, "before": b_score, "ci95_before": [round(lo, 4), round(hi, 4)] if lo is not None else None,
            "floor": GSM8K_FLOOR, "n": ((full or {}).get("gsm8k") or {}).get("n_samples")}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--since", required=True, help="candidate records from this time on")
    ap.add_argument("--merged", required=True)
    ap.add_argument("--engine", default="", help="candidate engine label in the record commit, e.g. gate/batch3@ed7d307")
    ap.add_argument("--env", default=None, help="candidate variant flags (the records' env field; default: any)")
    ap.add_argument("--before-app", default=BEFORE_APP, help="the last accepted engine's full run (fidelity + GSM8K)")
    ap.add_argument("--before-fidelity-app", default=None,
                    help="the accepted engine's fidelity run when it is not its full run (default: --before-app)")
    ap.add_argument("--after-app", default=None, help="the candidate's full run (default: the latest matching one)")
    ap.add_argument("--before-c16-app", default=BEFORE_C16_APP, help="the last accepted engine's c16 point")
    ap.add_argument("--c16-match", default="", help="substring the candidate c16 point's settings must contain")
    ap.add_argument("--c16-engine", default=None, help="engine label of the c16 point (default: --engine)")
    ap.add_argument("--optests", default=None,
                    help="engine label of the op-test run (default: --engine); 'n/a' for a config-only variant")
    ap.add_argument("--cpu-tests", default="", help="engine label whose CPU-suite op-test run must pass (optional)")
    ap.add_argument("--override-decode", default=None,
                    help="owner override (reason text) accepting an inconclusive per-gate decode-path check; recorded")
    ap.add_argument("--override-anchor", default=None,
                    help="owner override (reason text) accepting an inconclusive anchor drift check; recorded")
    ap.add_argument("--override-fixed", default=None,
                    help="owner override (reason text) accepting a failed fixed-position check (e.g. a position shown "
                         "bistable by a stability probe); recorded")
    ap.add_argument("--enforce-anchor", action="store_true",
                    help="fail on decode-path drift vs the fixed anchor (stage 1): from gate batch 4 on")
    ap.add_argument("--long-before", default="")
    ap.add_argument("--long-after-dir", default="")
    ap.add_argument("--oracle", default=os.path.join(ROOT, "data/oracle/oracle_vllm_20261201.json"))
    ap.add_argument("--note", default="", help="recorded with the verdict (e.g. a known open fault)")
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args()
    lane = ledger.read("dsv41-h200", "lane_a")
    points_all = ledger.read("dsv41-h200", "points")

    def candidate(r):
        return (r.get("t", "") >= a.since and a.engine in str(r.get("commit"))
                and (a.env is None or (r.get("env") or "") == a.env))

    fid = [r for r in lane if r.get("kind") == "fidelity_gate" and r.get("source") == "full run" and candidate(r)]
    if a.after_app:
        fid = [r for r in lane if r.get("kind") == "fidelity_gate" and r.get("app_id") == a.after_app]
    after = fid[-1] if fid else None
    full = next((r for r in lane if r.get("kind") == "full_model_4xH200" and after
                 and r.get("app_id") == after.get("app_id")), None)
    before = next((r for r in lane if r.get("kind") == "fidelity_gate"
                   and r.get("app_id") == (a.before_fidelity_app or a.before_app)), None)
    before_full = next((r for r in lane if r.get("kind") == "full_model_4xH200" and r.get("app_id") == a.before_app),
                       None)
    points = [p for p in points_all if p.get("t", "") >= a.since and p.get("kind") == "agentx_point"
              and p.get("conc") == 16 and (a.engine if a.c16_engine is None else a.c16_engine) in str(p.get("commit"))
              and a.c16_match in (p.get("settings") or "")]
    before_c16 = next((p for p in points_all if p.get("app_id") == a.before_c16_app and p.get("conc") == 16), None)
    out = {"tag": a.tag, "engine": a.engine, "env": a.env, "after_app": (after or {}).get("app_id"),
           "before_app": a.before_app, "checks": {}}
    # (a) fidelity
    fa = {}
    if after and before:
        ca, cb = classes(after["report"]), classes(before["report"])
        for name in ("prompt", "continuation"):
            x, y = ca[name], cb[name]
            if x.get("n") and y.get("n"):
                ok = x["mean"] <= y["mean"] * TOL and x["p99"] <= y["p99"] * TOL
                fa[name] = {"pass": ok, "after_mean": x["mean"], "before_mean": y["mean"], "after_p99": x["p99"],
                            "before_p99": y["p99"], "n": x["n"]}
        # Decode path: common positions + row bootstrap (the full-set means compare different position sets).
        fa["decode_path"] = decode_common_check(after, before, override=a.override_decode)
        fa["fixed_positions"] = fixed_positions_gate(after, before)
        if a.override_fixed and not fa["fixed_positions"]["pass"] and fa["fixed_positions"]["verdict"] == "fail":
            fa["fixed_positions"].update(passed_by_override=True, override=a.override_fixed, **{"pass": True})
        x, y = ca["decode_path"], cb["decode_path"]
        if x.get("n") and y.get("n"):
            fa["decode_path"]["full_set_info"] = {"after_mean": x["mean"], "before_mean": y["mean"],
                                                  "after_n": x["n"], "before_n": y["n"]}
        if ca["top1"] is not None and cb["top1"] is not None:
            fa["top1_short_rows"] = {"pass": ca["top1"] >= cb["top1"] - 0.005, "after": ca["top1"], "before": cb["top1"]}
        out["vllm_band_info"] = band_check(after["report"])
        out["kl_after"], out["kl_before"] = kl_summary(after["report"]), kl_summary(before["report"])
    if a.long_before and a.long_after_dir:
        from long_row_top1 import top1
        now = top1(a.oracle, a.long_after_dir)
        for item in a.long_before.split(","):
            name, value = item.split("=")
            got = (now.get(name) or {}).get("top1_agreement")
            fa[f"top1_{name}"] = {"pass": got is not None and got >= float(value) - 0.005, "after": got,
                                  "before": float(value)}
    out["checks"]["a_fidelity"] = {"pass": bool(fa) and all(v["pass"] for v in fa.values()), **fa}
    # Drift: the same common-position decode check against the fixed anchor (stage 1), CI lower bound <= 1.25.
    anchor = next((r for r in lane if r.get("kind") == "fidelity_gate" and r.get("app_id") == ANCHOR_APP), None)
    if after and anchor and after.get("app_id") != ANCHOR_APP:
        from decode_common import ANCHOR_TOL
        drift = decode_common_check(after, anchor, tol=ANCHOR_TOL, override=a.override_anchor)
        drift["fixed_positions"] = fixed_positions_gate(after, anchor)
        if a.override_fixed and drift["fixed_positions"]["verdict"] == "fail":
            drift["fixed_positions"].update(passed_by_override=True, override=a.override_fixed, **{"pass": True})
        drift["pass"] = drift["pass"] and drift["fixed_positions"]["pass"]
        drift["enforced"] = a.enforce_anchor
        if a.enforce_anchor:
            out["checks"]["d_anchor_drift"] = drift
        else:
            out["anchor_drift_info"] = drift
    out["checks"]["b_gsm8k"] = gsm8k_check(full, before_full)
    # (c) AgentX c16 measured
    p = points[-1] if points else None
    keys = ("tput_per_gpu", "p90_intvty", "p90_ttft", "commit", "app_id")
    out["checks"]["c_agentx_c16"] = {"pass": p is not None, **({k: p.get(k) for k in keys} if p else {}),
                                     "before": {k: (before_c16 or {}).get(k) for k in keys}}
    label = a.engine if a.optests is None else a.optests
    if label == "n/a":
        out["checks"]["op_tests"] = {"pass": True, "note": "config-only variant: no code change to test"}
    else:
        ops = [r for r in lane if r.get("kind") == "op_tests" and label and label in str(r.get("commit"))
               and not r.get("selector") and r.get("suite", "gpu") == "gpu"]
        out["checks"]["op_tests"] = {"pass": bool(ops) and ops[-1].get("rc") == 0,
                                     "rc": ops[-1].get("rc") if ops else None,
                                     "app_id": ops[-1].get("app_id") if ops else None}
    if a.cpu_tests:
        cpu = [r for r in lane if r.get("kind") == "op_tests" and a.cpu_tests in str(r.get("commit"))
               and not r.get("selector") and r.get("suite") == "cpu"]
        out["checks"]["cpu_tests"] = {"pass": bool(cpu) and cpu[-1].get("rc") == 0,
                                      "rc": cpu[-1].get("rc") if cpu else None,
                                      "app_id": cpu[-1].get("app_id") if cpu else None}
    out["parity"] = (full or {}).get("parity")
    verdict = "confirmed" if all(c["pass"] for c in out["checks"].values()) else "rejected"
    rec = {"kind": "gate_done", "tag": a.tag, "verdict": verdict, **({"note": a.note} if a.note else {}),
           "merged": [m for m in a.merged.split(",") if m] if verdict == "confirmed" else [],
           "summary": ", ".join(f"{k}: {'pass' if v['pass'] else 'FAIL'}" for k, v in out["checks"].items())
           + (f" (fixed positions OVERRIDE: {fa['fixed_positions']['override']})"
              if (fa.get("fixed_positions") or {}).get("override") else "")
           + (f" (decode path {fa['decode_path'].get('verdict')}"
              + (f", OVERRIDE: {fa['decode_path']['override']}" if fa['decode_path'].get('override') else "") + ")"
              if "decode_path" in fa else "")
           + (f" (anchor {'pass' if drift_info.get('pass') else 'FAIL'}: decode {drift_info.get('verdict')}, fixed "
              f"{(drift_info.get('fixed_positions') or {}).get('verdict')}"
              + (f", OVERRIDE: {drift_info['override']}" if drift_info.get('override') else "") + ")"
              if (drift_info := out["checks"].get("d_anchor_drift") or out.get("anchor_drift_info")) else ""),
           "details": out}
    print(json.dumps(rec, indent=1, default=str))
    if a.write:
        ledger.append("dsv41-h200", "lane_a", rec)


if __name__ == "__main__":
    main()
