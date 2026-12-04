"""Turns graded answers into the scorecard's rows. The rule is the one in docs/benchmark_scorecard.md.

  python -m infra.bench.scorecard --vllm TAG[,TAG] --ours TAG[,TAG] graded.json...
"""
from __future__ import annotations

import argparse
import json
import math

LIMIT = 1.0  # points: the owner's rule (the owner, 2026-12-04 01:54: "let's loosen the error to -1%"; 0.5 before)
PARTIAL_OK = False  # True only for a run whose time budget ended (--partial)
CLOSE = 0.2  # points from the line: "re-run, close call"
Z = 1.96


def verdict(diff: float) -> str:
    """Points. The lead's rule of 2026-12-03 01:05: the observed difference decides; the noise is only shown."""
    out = "pass" if diff >= -LIMIT else "fail"
    return out + (" (re-run, close call)" if abs(diff + LIMIT) <= CLOSE else "")


def first_rule(diff: float, noise: float) -> str:
    """The rule written before any score (docs/benchmark_scorecard.md), kept so both readings can be shown."""
    if diff >= -LIMIT and (noise < LIMIT or diff - noise >= -LIMIT):
        return "settled: pass"
    if diff < -LIMIT and (noise < LIMIT or diff + noise < -LIMIT):
        return "settled: fail"
    return "not settled"


def per_question(graded: dict, tag: str, bench: str) -> tuple[dict, dict]:
    """{question: mean of its 0/1 results over the passes}, and counts over all passes."""
    got: dict[str, list[int]] = {}
    info = {"passes": 0, "errors": 0, "cut_off": 0, "asked": 0, "of": 0}
    for key, v in graded.items():
        if not isinstance(v, dict) or key.split("|")[0] not in tag.split(",") or key.split("|")[1] != bench:
            continue
        if v["n"] < v["of"] and not PARTIAL_OK:  # a stopped run's unfinished file is never scored
            continue
        info["passes"] += 1
        for k in ("errors", "cut_off"):
            info[k] += v[k]
        info["asked"], info["of"] = v["n"], v["of"]
        for qid, ok, *_ in v["rows"]:
            got.setdefault(qid, []).append(ok)
    return {q: sum(x) / len(x) for q, x in got.items()}, info


def compare(graded: dict, vllm: str, ours: str, bench: str, keep=None) -> dict | None:
    a, ia = per_question(graded, vllm, bench)
    b, ib = per_question(graded, ours, bench)
    ids = [q for q in a if q in b and (keep is None or keep(q))]  # only questions both engines answered
    n = len(ids)
    if n < 2:
        return None
    ma, mb = sum(a[q] for q in ids) / n, sum(b[q] for q in ids) / n
    d = [b[q] - a[q] for q in ids]
    mean = sum(d) / n
    se = math.sqrt(sum((x - mean) ** 2 for x in d) / (n - 1) / n)
    own = lambda p: math.sqrt(p * (1 - p) / n)  # noqa: E731
    diff, noise = 100 * mean, 100 * Z * se
    return {"bench": bench, "n": n, "vllm": ma, "ours": mb, "se_vllm": own(ma), "se_ours": own(mb),
            "diff_points": diff, "se_diff_points": 100 * se, "noise_points": noise, "verdict": verdict(diff), "first_rule": first_rule(diff, noise),
            "ours_only": sum(x > 0 for x in d), "vllm_only": sum(x < 0 for x in d), "info_vllm": ia, "info_ours": ib}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--vllm", required=True)
    ap.add_argument("--ours", required=True)
    ap.add_argument("--partial", action="store_true", help="also score unfinished files (a time budget ended)")
    ap.add_argument("graded", nargs="+")
    a = ap.parse_args()
    global PARTIAL_OK
    PARTIAL_OK = a.partial
    graded: dict = {}
    for path in a.graded:
        graded.update(json.load(open(path)))
    benches = [b for b in ("gsm8k", "math500", "mmlu_pro", "humaneval", "long")]
    for b in benches:
        rows = [compare(graded, a.vllm, a.ours, b)]
        if b == "long":
            rows += [compare(graded, a.vllm, a.ours, b, lambda q, L=L: q.split("/")[1] == L) for L in ("8000", "32000", "100000")]
            rows += [compare(graded, a.vllm, a.ours, b, lambda q, t=t: q.split("/")[2] == t) for t in ("codes", "trace", "lookup")]
        for name, r in zip(["all", "8k", "32k", "100k", "codes", "trace", "lookup"], rows):
            if r:
                print(f"{b:10s} {name:7s} n={r['n']:5d} vllm {r['vllm']:.4f}+-{r['se_vllm']:.4f} ours {r['ours']:.4f}+-"
                      f"{r['se_ours']:.4f} diff {r['diff_points']:+.2f} se {r['se_diff_points']:.2f} noise "
                      f"{r['noise_points']:.2f} {r['verdict']} [{r['first_rule']}] | only ours {r['ours_only']} only vllm {r['vllm_only']} | "
                      f"passes {r['info_vllm']['passes']}/{r['info_ours']['passes']} errors {r['info_vllm']['errors']}/"
                      f"{r['info_ours']['errors']} cut off {r['info_vllm']['cut_off']}/{r['info_ours']['cut_off']}")


if __name__ == "__main__":
    main()
