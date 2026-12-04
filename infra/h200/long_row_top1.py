"""Merge gate (a), long rows: top-1 agreement with the vLLM oracle on the parity pass (CPU only).

  python -m infra.h200.long_row_top1 <oracle.json> <dir with parity_driver*.json> [--min-tokens 8193]
"""
from __future__ import annotations

import glob
import json
import sys


def top1(oracle_path: str, parity_dir: str, min_tokens: int = 8193) -> dict:
    oracle = json.load(open(oracle_path))
    ours = {}
    for path in glob.glob(f"{parity_dir}/parity_driver*.json"):
        for rec in json.load(open(path)):
            ours[rec["index"]] = rec
    out = {}
    for i, rec in sorted(ours.items()):
        row = oracle[i]
        n = len(row["prompt_ids"])
        if n < min_tokens:
            continue
        agree = total = 0
        for t in range(1, n):
            entry = (row["prompt_logprobs"] or [None] * n)[t]
            mine = rec["forced_top1"][t] if t < len(rec["forced_top1"]) else None
            if not entry or not mine:
                continue
            ref = next((int(k) for k, v in entry.items() if v.get("rank") == 1), None)
            if ref is None:
                continue
            total += 1
            agree += int(int(mine[0]) == ref)
        out[row["id"]] = {"positions": total, "top1_agreement": round(agree / max(total, 1), 4)}
    return out


if __name__ == "__main__":
    args = sys.argv[1:]
    min_tokens = int(args[args.index("--min-tokens") + 1]) if "--min-tokens" in args else 8193
    print(json.dumps(top1(args[0], args[1], min_tokens), indent=1))
