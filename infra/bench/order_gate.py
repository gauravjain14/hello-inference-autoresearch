"""The quality gate on a benchmark where one question is worth more than 0.5 points (the 68 long prompts, HumanEval-164):
paired means over question orders, ours against the reference on the same orders (the owner's quality rule, decided by the
lead on the owner's delegation, 2026-12-04; docs/benchmark_fixed.md, Quality).

Per order k (k = 0: the suite's own order; k >= 1: `--order-seed k`), D_k = ours_k - ref_k in points. Over the orders both
sides ran: mean(D), its standard deviation and the one-sided 90% bounds mean +/- t(0.90, n-1) sd / sqrt(n).
  loss      the upper bound is below -LOSS_POINTS (ours is lower by more than 1.0 point with 90% confidence)
  pass      otherwise; settled when the lower bound is at -LOSS_POINTS or above, or at MAX_ORDERS orders
  not settled: the bounds straddle -LOSS_POINTS below MAX_ORDERS orders (run more orders); fewer than MIN_ORDERS pairs: no
  verdict. LOSS_POINTS: 1.0 since the owner's word on 2026-12-04 01:54 ("let's loosen the error to -1%. -0.5% is too
  tight"); 0.5 before. The rule applies by a question's weight (QUESTION_POINTS, still 0.5).
Why: with 68 questions one question is 1.47 points, a single run's runaway replies re-roll with any change of numerics, and
the same setting on the same engine passed or failed by question order alone (docs/inkling_variants.md). Large benchmarks
(GSM8K, MATH-500: one question under 0.5 points) keep the single-run rule.

Our sessions count only with config_check ok (the setting's own serving config, read back key by key).

    python -m infra.bench.order_gate --bench trace32k --ours trace-ours-release-farloop --ref trace-vllm DIR...
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import re
import statistics as st
from pathlib import Path

QUESTION_POINTS = 0.5  # the order rule decides a benchmark whose single question is worth more than this
LOSS_POINTS = 1.0  # a loss: the one-sided 90% upper bound of mean(ours - ref) below -LOSS_POINTS (the owner, 2026-12-04 01:54)
RULE_POINTS = LOSS_POINTS  # the name before the split
MIN_ORDERS = 4
MAX_ORDERS = 10
T90 = {1: 3.078, 2: 1.886, 3: 1.638, 4: 1.533, 5: 1.476, 6: 1.440, 7: 1.415, 8: 1.397, 9: 1.383, 10: 1.372, 11: 1.363,
       12: 1.356, 13: 1.350, 14: 1.345, 15: 1.341, 19: 1.328, 29: 1.311}  # one-sided 90% Student t by degrees of freedom


def applies(questions: int) -> bool:
    """The order rule decides a benchmark whose single question is worth more than QUESTION_POINTS points."""
    return 100.0 / questions > QUESTION_POINTS


def t90(df: int) -> float:
    return T90.get(df) or T90[max(k for k in T90 if k <= df)]


_TREES: dict = {}


REPO = Path(__file__).resolve().parents[2]  # the repository whose history resolves the sessions' commits


def engine_tree(commit: str | None, repo: Path | None = None) -> str | None:
    """A commit's engine as its content: the git tree of engine/ (commits that differ only outside engine/ run the same
    engine); the commit itself when the repository (`repo`, default REPO) can't resolve it."""
    if not commit:
        return None
    repo = Path(repo or REPO)
    key = (str(repo), commit)
    if key not in _TREES:
        import subprocess
        r = subprocess.run(["git", "rev-parse", f"{commit}:engine"], cwd=str(repo), capture_output=True, text=True)
        _TREES[key] = ("tree:" + r.stdout.strip()[:12]) if r.returncode == 0 else commit
    return _TREES[key]


def _tag_re(prefix: str) -> re.Pattern:
    return re.compile(rf"^{re.escape(prefix)}(?:-o(?P<order>\d+))?-(?P<stamp>\d{{4}}-\d{{6}})$")


def _record(tag: str, dirs: list[Path]) -> dict | None:
    for d in dirs:
        f = d / f"{tag}.json"
        if f.exists():
            try:
                return json.loads(f.read_text())
            except ValueError:
                return None
    return None


def sessions(dirs: list[str | Path], bench: str, prefix: str, need_config_check: bool,
             engines: list[str] | None = None) -> tuple[dict, list[dict]]:
    """{order: {tag, right, of, cut, graded, engine}} for one side (the latest session per order), and the sessions left
    out with why. Reads graded-*.json in `dirs` (rows: [id, correct, finish, n_out, ...]). `engines`: keep only sessions
    whose record's engine_commit (or commit) starts with one of these."""
    dirs = [Path(d) for d in dirs]
    rx, found, left = _tag_re(prefix), {}, []
    for d in dirs:
        for f in sorted(glob.glob(str(d / "graded-*.json"))):
            try:
                g = json.loads(Path(f).read_text())
            except ValueError:
                continue
            for key, v in g.items():
                if not isinstance(v, dict) or f"|{bench}|" not in key:
                    continue
                tag = key.split("|")[0]
                m = rx.match(tag)
                if not m:
                    continue
                rows = v.get("rows") or []
                found[tag] = {"tag": tag, "order": int(m.group("order") or 0), "stamp": m.group("stamp"),
                              "right": sum(1 for r in rows if r[1]), "of": len(rows),
                              "cut": sum(1 for r in rows if r[2] == "length"), "graded": Path(f).name}
    out: dict[int, dict] = {}
    for s in sorted(found.values(), key=lambda s: s["stamp"]):
        rec = _record(s["tag"], dirs) or {}
        s["commit"] = str(rec.get("engine_commit") or rec.get("commit") or "").replace("+dirty", "")[:12] or None
        s["engine"] = engine_tree(s["commit"])
        if engines and s["engine"] not in {engine_tree(e) for e in engines}:
            left.append({**s, "why": f"engine {s['engine']} is not one of {engines}"})
            continue
        if need_config_check:
            cc = rec.get("config_check") or {}
            if not cc.get("ok"):
                left.append({**s, "why": "no config_check ok in its record (not the setting's own serving config)"})
                continue
        if s["order"] in out:
            left.append({**out[s["order"]], "why": f"a later session ran order {s['order']} ({s['tag']})"})
        out[s["order"]] = s
    return out, left


def verdict(ours: dict, ref: dict, questions: int) -> dict:
    """The paired-orders verdict from {order: {right}} of each side."""
    pt = 100.0 / questions
    orders = sorted(set(ours) & set(ref))
    pairs = [{"order": o, "ours": ours[o]["right"], "ref": ref[o]["right"], "ours_tag": ours[o].get("tag"),
              "ref_tag": ref[o].get("tag"), "d_points": round((ours[o]["right"] - ref[o]["right"]) * pt, 3)} for o in orders]
    out = {"rule": f"loss if the one-sided 90% upper bound of mean(ours - ref) is below -{LOSS_POINTS} points; at least "
                   f"{MIN_ORDERS} orders; settled when the lower bound is at -{LOSS_POINTS} or above, or at {MAX_ORDERS} orders",
           "loss_points": LOSS_POINTS,
           "questions": questions, "points_per_question": round(pt, 4), "pairs": pairs, "n": len(pairs),
           "unpaired": {"ours": sorted(set(ours) - set(ref)), "ref": sorted(set(ref) - set(ours))}}
    if len(pairs) < MIN_ORDERS:
        return {**out, "verdict": "no verdict", "settled": False,
                "why": f"{len(pairs)} paired order(s); the rule needs at least {MIN_ORDERS}"}
    d = [p["d_points"] for p in pairs]
    m, s = st.mean(d), st.stdev(d)
    half = t90(len(d) - 1) * s / math.sqrt(len(d))
    ub, lb = m + half, m - half
    out.update(mean_points=round(m, 3), sd_points=round(s, 3), upper90=round(ub, 3), lower90=round(lb, 3))
    if ub < -LOSS_POINTS:
        return {**out, "verdict": "loss", "settled": True,
                "why": f"ours is below the reference by more than {LOSS_POINTS} points with 90% confidence (upper bound {ub:+.2f})"}
    if lb >= -LOSS_POINTS:
        return {**out, "verdict": "pass", "settled": True, "why": f"the lower bound {lb:+.2f} is at -{LOSS_POINTS} or above"}
    if len(d) >= MAX_ORDERS:
        return {**out, "verdict": "pass", "settled": True,
                "why": f"no loss shown at {len(d)} orders (bounds {lb:+.2f} to {ub:+.2f} straddle -{LOSS_POINTS})"}
    return {**out, "verdict": "pass", "settled": False,
            "why": f"no loss shown so far, but the bounds {lb:+.2f} to {ub:+.2f} straddle -{LOSS_POINTS}: run more orders "
                   f"(up to {MAX_ORDERS})"}


def gate(dirs: list[str | Path], bench: str, ours_prefix: str, ref_prefix: str, questions: int,
         engines: list[str] | None = None) -> dict:
    """The verdict with every session it used. `engines`: our engine commits to count (one engine per verdict; with
    sessions of several, the verdict names them and says it mixes engines)."""
    ours, left_o = sessions(dirs, bench, ours_prefix, need_config_check=True, engines=engines)
    ref, left_r = sessions(dirs, bench, ref_prefix, need_config_check=False)
    v = verdict(ours, ref, questions)
    used = sorted({str(s.get("engine")) for o, s in ours.items() if o in {p["order"] for p in v["pairs"]}})
    if len(used) > 1:
        v["why"] = f"{v['why']}; mixes our engines {used}: give --engine to judge one"
    return {**v, "bench": bench, "ours": ours_prefix, "ref": ref_prefix, "our_engines": used,
            "ours_runs": {o: {k: s.get(k) for k in ("tag", "right", "cut", "graded", "commit", "engine")} for o, s in sorted(ours.items())},
            "ref_runs": {o: {k: s.get(k) for k in ("tag", "right", "cut", "graded")} for o, s in sorted(ref.items())},
            "left_out": left_o + left_r}


QUESTIONS = {"trace32k": 68, "humaneval32k": 164}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bench", required=True, choices=sorted(QUESTIONS))
    ap.add_argument("--ours", required=True, help="our sessions' tag prefix, e.g. trace-ours-release-farloop")
    ap.add_argument("--ref", required=True, help="the reference's tag prefix, e.g. trace-vllm")
    ap.add_argument("--write", help="write the verdict record here (JSON)")
    ap.add_argument("--engine", action="append", help="count only our sessions of this engine commit (repeatable)")
    ap.add_argument("dirs", nargs="+")
    a = ap.parse_args(argv)
    g = gate(a.dirs, a.bench, a.ours, a.ref, QUESTIONS[a.bench], a.engine)
    for p in g["pairs"]:
        print(f"order {p['order']}: ours {p['ours']} ({p['ours_tag']}), reference {p['ref']} ({p['ref_tag']}), "
              f"D {p['d_points']:+.2f} points")
    print(f"{g['bench']} {g['ours']} vs {g['ref']}: {g['verdict']}{'' if g.get('settled') else ' (not settled)'}: {g['why']}"
          + (f"; mean {g['mean_points']:+.2f}, bounds {g['lower90']:+.2f} to {g['upper90']:+.2f}" if "mean_points" in g else ""))
    if a.write:
        Path(a.write).write_text(json.dumps(g, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
