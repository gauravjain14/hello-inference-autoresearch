"""Stage-1 KL starting point from data already recorded (CPU only, no GPU run).

  python -m infra.h200.kl_stage1 <oracle.json> <dir with parity_driver*.json>

The stage-1 parity pass stored, per position, our logprob of the actual next token and our top-1; the vLLM oracle stored
vLLM's logprob of the actual token (prompt_logprobs; top-5 on generated tokens). With only those, per-position KL is
bounded from below on the two-bin partition {actual token, everything else}:
    KL2 = p log(p/q) + (1-p) log((1-p)/(1-q)),  p = vLLM prob of the actual token, q = ours
(data-processing inequality: the true KL is at least this). k3 on the actual token is exact for that token.
The vLLM noise floor comes from the oracle's own duplicate rows (`*_off` / `*_on`: identical prompt ids, two
requests to the same server).
"""
from __future__ import annotations

import glob
import json
import sys

import numpy as np


def kl2(lp_p: np.ndarray, lp_q: np.ndarray) -> np.ndarray:
    p = np.exp(lp_p.astype(np.float64)).clip(1e-300, 1 - 1e-16)
    q = np.exp(lp_q.astype(np.float64)).clip(1e-300, 1 - 1e-16)
    return p * (np.log(p) - np.log(q)) + (1 - p) * (np.log1p(-p) - np.log1p(-q))


def k3(lp_p: np.ndarray, lp_q: np.ndarray) -> np.ndarray:
    log_r = lp_q.astype(np.float64) - lp_p.astype(np.float64)
    return np.expm1(log_r) - log_r


def stats(x: np.ndarray) -> dict:
    x = x[np.isfinite(x)]
    if not len(x):
        return {"n": 0}
    return {"n": int(len(x)), "mean": float(x.mean()), "p50": float(np.median(x)), "p99": float(np.percentile(x, 99)),
            "max": float(x.max()), "frac_below_1e-5": float((x < 1e-5).mean())}


def oracle_prompt_lps(row: dict) -> np.ndarray:
    ids = row["prompt_ids"]
    out = np.full(len(ids), np.nan)
    for t, entry in enumerate(row["prompt_logprobs"] or []):
        if entry and str(ids[t]) in entry:
            out[t] = entry[str(ids[t])]["logprob"]
    return out


def main() -> None:
    oracle = json.load(open(sys.argv[1]))
    ours = {}
    for path in glob.glob(f"{sys.argv[2]}/parity_driver*.json"):
        for rec in json.load(open(path)):
            ours[rec["index"]] = rec
    report = {"rows": len(ours)}
    p_kl, p_k3, g_kl, g_k3 = [], [], [], []
    for i, rec in ours.items():
        row = oracle[i]
        n = len(row["prompt_ids"])
        mine = np.array([np.nan if x is None else x for x in rec["forced_logprobs"]], dtype=np.float64)
        ref = oracle_prompt_lps(row)
        p_kl.append(kl2(ref[1:n], mine[1:n]))
        p_k3.append(k3(ref[1:n], mine[1:n]))
        gen_ref = np.array((row.get("logprobs") or {}).get("token_logprobs") or [], dtype=np.float64)
        gen_ours = mine[n:n + len(gen_ref)]
        if len(gen_ours) == len(gen_ref) and len(gen_ref):
            g_kl.append(kl2(gen_ref, gen_ours))
            g_k3.append(k3(gen_ref, gen_ours))
    report["ours_vs_vllm_prompt"] = {"kl_two_bin_lower_bound": stats(np.concatenate(p_kl)),
                                     "k3_actual": stats(np.concatenate(p_k3))}
    if g_kl:
        report["ours_vs_vllm_continuation_teacher_forced"] = {"kl_two_bin_lower_bound": stats(np.concatenate(g_kl)),
                                                              "k3_actual": stats(np.concatenate(g_k3))}
    # vLLM vs vLLM: duplicate rows with identical prompt ids
    by_base = {}
    for i, row in enumerate(oracle):
        base = row["id"].rsplit("_", 1)[0]
        by_base.setdefault(base, []).append(i)
    d_kl, d_k3 = [], []
    pairs = 0
    for base, idx in by_base.items():
        if len(idx) < 2 or oracle[idx[0]]["prompt_ids"] != oracle[idx[1]]["prompt_ids"]:
            continue
        a, b = oracle_prompt_lps(oracle[idx[0]]), oracle_prompt_lps(oracle[idx[1]])
        d_kl.append(kl2(a[1:], b[1:]))
        d_k3.append(k3(a[1:], b[1:]))
        pairs += 1
    if d_kl:
        report["vllm_vs_vllm_duplicate_prompts"] = {"pairs": pairs, "kl_two_bin_lower_bound": stats(np.concatenate(d_kl)),
                                                    "k3_actual": stats(np.concatenate(d_k3))}
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
