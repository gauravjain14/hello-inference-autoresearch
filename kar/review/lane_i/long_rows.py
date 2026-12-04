"""Long-row agreement between two scored copies of the same oracle rows: every position, no exclusions (the lead's
requalification rule, 2026-12-02, fixed before any new number existed).

    python long_rows.py <reference oracle dir> <candidate dir> [more candidate dirs]    (row*.npz with `actual`)

Per row and pooled, over prompt positions 1..n_prompt-1: KL k3 mean, top-1 agreement (when ids are present), mean
|d logprob|, and counts at k3 > 100, |d| > 1 and |d| > 5, the last two in each direction (candidate higher / lower).
"""
import sys
from pathlib import Path

import numpy as np


def load(d: Path, row: int) -> dict:
    return dict(np.load(d / f"row{row}.npz"))


def stats(p: np.ndarray, q: np.ndarray, ref_top=None, cand_top=None) -> dict:
    d = q - p
    k3 = np.expm1(np.clip(d, -50, 50)) - d
    out = {"n": len(p), "k3_mean": k3.mean(), "mean_abs_d": np.abs(d).mean(), "k3>100": int((k3 > 100).sum())}
    for t in (1, 5):
        out[f"higher_by>{t}"], out[f"lower_by>{t}"] = int((d > t).sum()), int((d < -t).sum())
    if ref_top is not None and cand_top is not None:
        out["top1"] = float((ref_top == cand_top).mean())
    return out


def main(argv: list[str]) -> None:
    ref = Path(argv[0])
    rows = sorted(int(f.stem[3:]) for f in ref.glob("row*.npz"))
    rows = [r for r in rows if int(load(ref, r)["n_prompt"]) > 4096]
    for cand in map(Path, argv[1:]):
        print(cand)
        pool = []
        for r in rows:
            a, b = load(ref, r), load(cand, r)
            n = int(a["n_prompt"])
            p, q = a["actual"][1:n].astype(np.float64), b["actual"][1:n].astype(np.float64)
            m = np.isfinite(p) & np.isfinite(q)
            tops = [x[k][1:n, 0][m] if k in x else None for x, k in ((a, "ids"), (b, "top_ids" if "top_ids" in b else "ids"))]
            pool.append((p[m], q[m], *tops))
            print("  row", r, {k: round(v, 4) for k, v in stats(*pool[-1]).items()})
        joined = [None if any(x[i] is None for x in pool) else np.concatenate([x[i] for x in pool]) for i in range(4)]
        print("  pooled", {k: round(v, 4) for k, v in stats(*joined).items()})


if __name__ == "__main__":
    main(sys.argv[1:])
