"""Decode-path fidelity on common positions (merge-gate rule; amended 2026-12-02 by the lead, then fixed after review).

The decode-path class scores our greedy continuation against vLLM run A's at the positions where the two histories
are still identical (through the first differing token). Two engines reach different position sets: one that agrees
with vLLM longer contributes later positions. Comparing their means compares different sets (a selection effect), so
the gate compares the two engines on the positions both reach (per row, the shorter of the two shared-history
windows) and judges the ratio of means with a row bootstrap (95% interval). Verdicts, in order:

  missing rows   a reference row (prompt <= MAX_PROMPT tokens) is missing from either run           blocks
  fail           early divergence (diverging earlier is a regression, and it shrinks the common positions until
                 the KL check cannot fail): the candidate's mean shared window over the accepted engine's is
                 below WINDOW_FLOOR (0.7), or below WINDOW_RATIO (0.8) with the interval's upper bound at or below
                 1.0 (per-row windows are not used: they swing by 100+ tokens on near-tie flips between accepted
                 engines and between vLLM's own runs)
  fail           KL: ratio of means above `tol` (1.10; anchor 1.25) and the interval's lower bound above 1.00
  inconclusive   fewer than MIN_POSITIONS (300) common positions, or fewer than MIN_ROWS (15) independent rows
                 with at least MIN_ROW_POSITIONS (5) common positions, or no usable bootstrap resample      blocks
                 (an explicit owner override in gate_verdict can accept it)
  pass           otherwise

Per-row check on fixed positions (fixed_position_check; prompt plus vLLM's forced continuation, the same positions
in both runs, so no selection effect), applied per row (not per merged unit: a prefix-cache or KV-reuse fault can hit
one row of an on/off pair):
  * fail if any row's mean KL rises more than ROW_KL_RATIO (3x) and by at least ROW_KL_ABS (0.02; accepted row means
    are 0.015-0.025 and the largest natural rise outside the chat02 fault is 0.0067);
  * fail if, on a short row (at most SHORT_ROW_POSITIONS = 2,048 scored positions), any position exceeds POSITION_KL
    (5 nats) where the accepted engine was under POSITION_KL_BEFORE (1 nat): no short row has such a spike in any
    non-faulty engine pair. On longer rows such spikes are information only (the 7.3k-token row has 2-12 per pair in
    both directions; vLLM's own B vs A has 8), so a localized fault there is invisible to both rules;
  * a row with no finite positions blocks (inconclusive).
A fault confined to a few rows or positions (the chat02 position-33 leak, 12.6 nats, that batch 1 brought in: row
mean 0.230 vs 0.039) barely moves the class means.

Independent rows: reference rows whose vLLM continuations agree on at least DUPLICATE_AGREEMENT (80%) of their
positions are one unit (the oracle has thinking on/off pairs of the same question, e.g. rows 5 and 17 identical, 3 and
15 at 88%); the bootstrap resamples these units and the row minimum counts them.
"""
from __future__ import annotations

import glob
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from kl_report import kl_topk, load_rows  # noqa: E402

TOL = 1.10
ANCHOR_TOL = 1.25    # drift check against the fixed anchor (stage 1), enforced from gate batch 4
MIN_POSITIONS = 300
MIN_ROWS = 15
MIN_ROW_POSITIONS = 5
WINDOW_RATIO = 0.8
WINDOW_FLOOR = 0.7   # real engine pairs span 0.83-1.31
DUPLICATE_AGREEMENT = 0.8
ROW_KL_RATIO = 3.0
ROW_KL_ABS = 0.02
SHORT_ROW_POSITIONS = 2048
POSITION_KL = 5.0
POSITION_KL_BEFORE = 1.0
MAX_PROMPT = 8192    # fidelity rows are capped at 8k prompt tokens; longer rows are judged by parity top-1
BOOTSTRAP = 4000


def shared_window(ref: dict, ours: dict) -> int:
    """Positions 0..k-1 whose history matches vLLM's greedy path (through the first differing token)."""
    n = min(len(ref["ids"]), len(ours["ids"]))
    diff = np.nonzero(ref["ids"][:n] != ours["ids"][:n])[0]
    first = int(diff[0]) if len(diff) else n
    return min(first + 1, n)


def expected_rows(ref: dict[int, dict], max_prompt: int = MAX_PROMPT) -> list[int]:
    return sorted(i for i, r in ref.items() if int(r.get("n_prompt", 0)) <= max_prompt)


def independent_units(ref: dict[int, dict], rows: list[int]) -> list[list[int]]:
    """Group rows whose reference continuations agree position-wise on >= DUPLICATE_AGREEMENT (union-find)."""
    parent = {i: i for i in rows}

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for x, i in enumerate(rows):
        for j in rows[x + 1:]:
            a, b = np.asarray(ref[i]["ids"]), np.asarray(ref[j]["ids"])
            n = min(len(a), len(b))
            if n and float((a[:n] == b[:n]).mean()) >= DUPLICATE_AGREEMENT:
                parent[find(j)] = find(i)
    groups: dict[int, list[int]] = {}
    for i in rows:
        groups.setdefault(find(i), []).append(i)
    return sorted(groups.values())


def per_row_common(ref: dict[int, dict], after: dict[int, dict], before: dict[int, dict], rows: list[int]):
    """Per row: (after KL, before KL, after window, before window) on that row's common positions."""
    out = []
    for i in rows:
        r = ref[i]
        wa, wb = shared_window(r, after[i]), shared_window(r, before[i])
        k = min(wa, wb)
        a = kl_topk(r["top_ids"][:k], r["top_lps"][:k], after[i]["top_ids"][:k], after[i]["top_lps"][:k])
        b = kl_topk(r["top_ids"][:k], r["top_lps"][:k], before[i]["top_ids"][:k], before[i]["top_lps"][:k])
        keep = np.isfinite(a) & np.isfinite(b)
        out.append((a[keep], b[keep], wa, wb))
    return out


def _bootstrap(rng, n_rows: int, statistic) -> list[float]:
    values = []
    for _ in range(BOOTSTRAP):
        value = statistic(rng.integers(0, n_rows, n_rows))
        if value is not None and np.isfinite(value):
            values.append(value)
    return values


def compare(ref: dict[int, dict], after: dict[int, dict], before: dict[int, dict], *, seed: int = 0,
            tol: float = TOL, max_prompt: int = MAX_PROMPT) -> dict:
    expected = expected_rows(ref, max_prompt)
    missing = {"after": [i for i in expected if i not in after], "before": [i for i in expected if i not in before]}
    result = {"tol": tol, "expected_rows": len(expected), "missing_rows": missing, "min_positions": MIN_POSITIONS,
              "min_rows": MIN_ROWS, "min_row_positions": MIN_ROW_POSITIONS, "window_ratio_bound": WINDOW_RATIO,
              "window_floor": WINDOW_FLOOR, "reasons": []}
    if not expected or missing["after"] or missing["before"]:
        result["reasons"].append(f"missing rows: {missing}" if expected else "no reference rows")
        return {**result, "verdict": "missing rows"}
    per_row = dict(zip(expected, per_row_common(ref, after, before, expected)))
    units = independent_units(ref, expected)
    rng = np.random.default_rng(seed)
    # Per unit: KL sums (after, before), common positions, window sums (after, before).
    agg = np.array([[sum(float(per_row[i][0].sum()) for i in u), sum(float(per_row[i][1].sum()) for i in u),
                     sum(len(per_row[i][0]) for i in u), sum(per_row[i][2] for i in u), sum(per_row[i][3] for i in u)]
                    for u in units], dtype=np.float64).reshape(-1, 5)
    n = int(agg[:, 2].sum())
    counted = int((agg[:, 2] >= MIN_ROW_POSITIONS).sum())
    result.update(common_positions=n, rows=len(expected), independent_rows=len(units),
                  merged_units=[u for u in units if len(u) > 1], rows_with_min_positions=counted)
    # Early divergence.
    wa = np.array([per_row[i][2] for i in expected], dtype=np.float64)
    wb = np.array([per_row[i][3] for i in expected], dtype=np.float64)
    result.update(after_mean_window=float(wa.mean()), before_mean_window=float(wb.mean()),
                  after_median_window=float(np.median(wa)), before_median_window=float(np.median(wb)))
    window_ratio = float(agg[:, 3].sum() / agg[:, 4].sum()) if agg[:, 4].sum() > 0 else None
    windows = _bootstrap(rng, len(units),
                         lambda idx: agg[idx, 3].sum() / agg[idx, 4].sum() if agg[idx, 4].sum() > 0 else None)
    result["window_ratio"] = window_ratio
    result["window_ratio_ci95"] = [float(x) for x in np.percentile(windows, [2.5, 97.5])] if windows else None
    if window_ratio is not None and (window_ratio < WINDOW_FLOOR or (
            window_ratio < WINDOW_RATIO and result["window_ratio_ci95"] is not None
            and result["window_ratio_ci95"][1] <= 1.0)):
        result["reasons"].append(f"early divergence: mean shared window ratio {window_ratio:.3f}")
    # KL on the common positions.
    if n and agg[:, 1].sum() == 0:
        # Zero KL for the accepted engine on every common position: identical if the candidate is also zero,
        # otherwise any divergence is a regression from an exact match.
        same = agg[:, 0].sum() == 0
        result.update(after_mean=float(agg[:, 0].sum() / n), before_mean=0.0,
                      ratio=1.0 if same else float("inf"),
                      ratio_ci95=[1.0, 1.0] if same else [float("inf"), float("inf")])
        if not same:
            result["reasons"].append("KL regression: the accepted engine matches exactly on the common positions")
    elif n:
        a_all = np.concatenate([per_row[i][0] for i in expected])
        b_all = np.concatenate([per_row[i][1] for i in expected])
        result.update(after_mean=float(a_all.mean()), before_mean=float(b_all.mean()),
                      after_p99=float(np.percentile(a_all, 99)), before_p99=float(np.percentile(b_all, 99)),
                      ratio=float(agg[:, 0].sum() / agg[:, 1].sum()))
        ratios = _bootstrap(rng, len(units),
                            lambda idx: agg[idx, 0].sum() / agg[idx, 1].sum() if agg[idx, 1].sum() > 0 else None)
        if ratios:
            lo, mid, hi = (float(x) for x in np.percentile(ratios, [2.5, 50, 97.5]))
            result["ratio_ci95"], result["ratio_bootstrap_median"] = [lo, hi], mid
            if result["ratio"] > tol and lo > 1.0:
                result["reasons"].append(f"KL regression: ratio {result['ratio']:.3f} > {tol} with CI lower {lo:.3f} > 1")
    if any(r.startswith(("early divergence", "KL regression")) for r in result["reasons"]):
        return {**result, "verdict": "fail"}
    short = []
    if n < MIN_POSITIONS:
        short.append(f"{n} common positions < {MIN_POSITIONS}")
    if counted < MIN_ROWS:
        short.append(f"{counted} independent rows with >= {MIN_ROW_POSITIONS} common positions < {MIN_ROWS}")
    if "ratio_ci95" not in result:
        short.append("no usable bootstrap resample")
    if short:
        result["reasons"].extend(short)
        return {**result, "verdict": "inconclusive"}
    return {**result, "verdict": "pass"}


def fixed_position_check(ref: dict[int, dict], after: dict[int, dict], before: dict[int, dict],
                         units_from: dict[int, dict] | None = None, max_prompt: int = MAX_PROMPT) -> dict:
    """Per-row and per-position KL(vLLM || ours) on the teacher-forced rows (prompt + vLLM's continuation): `ref` is
    vLLM run A's prompt scoring (lps), `after` / `before` our prompt scoring (tgt_lps on vLLM's top-k). Rows are
    grouped into independent units by their decode-path continuations (`units_from`, vLLM gen A) when given."""
    from kl_report import kl_ours

    expected = expected_rows(ref, max_prompt)
    missing = {"after": [i for i in expected if i not in after], "before": [i for i in expected if i not in before]}
    result = {"expected_rows": len(expected), "missing_rows": missing, "row_kl_ratio": ROW_KL_RATIO,
              "row_kl_abs": ROW_KL_ABS, "position_kl": POSITION_KL, "position_kl_before": POSITION_KL_BEFORE,
              "reasons": []}
    if not expected or missing["after"] or missing["before"]:
        result["reasons"].append(f"missing rows: {missing}" if expected else "no reference rows")
        return {**result, "verdict": "missing rows"}
    units = independent_units(units_from, [i for i in expected if i in units_from]) if units_from else [[i] for i in expected]
    rows_out, positions, empty = [], [], []
    for i in expected:
        ka, kb = kl_ours(ref[i], after[i]), kl_ours(ref[i], before[i])
        keep = np.isfinite(ka) & np.isfinite(kb)
        if not keep.any():
            empty.append(i)
            continue
        am, bm = float(ka[keep].mean()), float(kb[keep].mean())
        short = int(keep.sum()) <= SHORT_ROW_POSITIONS
        rows_out.append({"row": i, "after_mean": am, "before_mean": bm, "ratio": am / bm if bm > 0 else None,
                         "positions": int(keep.sum()), "short": short})
        if am > ROW_KL_RATIO * bm and am - bm >= ROW_KL_ABS:
            result["reasons"].append(f"row regression on row {i}: mean KL {am:.4f} vs {bm:.4f}")
        for pos in np.nonzero(keep & (ka > POSITION_KL) & (kb < POSITION_KL_BEFORE))[0]:
            positions.append({"row": i, "position": int(pos), "after": float(ka[pos]), "before": float(kb[pos]),
                              "gating": short})
    gating = [x for x in positions if x["gating"]]
    if gating:
        result["reasons"].append(f"position regression on short rows: {[(x['row'], x['position']) for x in gating]}")
    worst = sorted(rows_out, key=lambda r: -(r["ratio"] or 0))[:3]
    result.update(units=len(units), worst_rows=worst, positions=positions[:20],
                  position_spikes_info=len(positions) - len(gating),
                  max_row_ratio=max(((r["ratio"] or 0) for r in rows_out), default=None),
                  max_row_rise=max((r["after_mean"] - r["before_mean"] for r in rows_out), default=None))
    if result["reasons"]:
        return {**result, "verdict": "fail"}
    if empty:
        result["reasons"].append(f"rows without finite positions: {empty}")
        return {**result, "verdict": "inconclusive"}
    return {**result, "verdict": "pass"}


def gate_check(result: dict, override: str | None = None) -> dict:
    """A compare() result as a gate check: only "pass" passes; "inconclusive" passes only with an owner override."""
    ok = result["verdict"] == "pass" or (result["verdict"] == "inconclusive" and bool(override))
    return {"pass": ok, **result, **({"override": override} if override and result["verdict"] == "inconclusive"
                                     else {})}


def load_ours(path: str) -> dict[int, dict]:
    return {int(Path(p).stem.removeprefix("gen_row")): dict(np.load(p)) for p in glob.glob(f"{path}/gen_row*.npz")}


def fetch(remote_dir: str, local_dir: str, pattern: str) -> str:
    """Copy the decode-path rows of one run from the arc-results volume (once; cached under state/)."""
    os.makedirs(local_dir, exist_ok=True)
    if glob.glob(f"{local_dir}/{pattern}"):
        return local_dir
    listing = subprocess.run([sys.executable, "-m", "modal", "volume", "ls", "arc-results", remote_dir],
                             capture_output=True, text=True, check=True).stdout.split()
    for path in listing:
        if Path(path).match(pattern):
            subprocess.run([sys.executable, "-m", "modal", "volume", "get", "--force", "arc-results", path,
                            local_dir + "/"], capture_output=True, check=True)
    return local_dir
