"""Compare the truncated-model smoke outputs (greedy ids + logprobs, prompt logprob mean) of two lane M bench1
artifacts: the parity check for decode-path changes on 1x H200 (prefill is unchanged, so differences come from the
decode/verify/draft graph).

  python -m infra.h200.lane_m_compare runs/dsv41-h200/artifacts/lane_m/bench1_A.json bench1_B.json
"""
from __future__ import annotations

import json
import sys


def compare(a_path: str, b_path: str) -> dict:
    a = json.load(open(a_path))["status"].get("smoke") or []
    b = json.load(open(b_path))["status"].get("smoke") or []
    rows = []
    for x, y in zip(a, b):
        same = 0
        for i, j in zip(x["ids"], y["ids"]):
            if i != j:
                break
            same += 1
        n = min(len(x["logprobs"]), len(y["logprobs"]), same)
        deltas = [abs(p - q) for p, q in zip(x["logprobs"][:n], y["logprobs"][:n])]
        rows.append({"n_prompt": x["n_prompt"], "ids_equal": x["ids"] == y["ids"], "leading_equal": same,
                     "of": len(x["ids"]), "max_dlogprob_on_shared": round(max(deltas), 6) if deltas else None,
                     "mean_dlogprob_on_shared": round(sum(deltas) / len(deltas), 6) if deltas else None,
                     "prompt_lp_mean_delta": round(abs(x["prompt_lp_mean"] - y["prompt_lp_mean"]), 6)})
    return {"rows": rows, "all_ids_equal": all(r["ids_equal"] for r in rows) and len(a) == len(b) > 0}


if __name__ == "__main__":
    print(json.dumps(compare(sys.argv[1], sys.argv[2]), indent=1))
