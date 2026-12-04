"""Fidelity gate metrics: per-token KL between next-token distributions, from top-k logprobs (CPU only).

  python -m infra.h200.kl_report --vllm DIR [--ours DIR] [--out report.json]

DIR layouts: vLLM `<tag>/run_a/row<i>.npz` (+ run_b ...) from infra/h200/vllm_fidelity.py; ours
`<run>/fidelity_ours/row<i>.npz` from arc_v41_harness.run_fidelity.

KL(P_ref || Q) is computed on a partition of the vocabulary: every token of the reference's top-k gets its own bin and
everything else is one tail bin. By the data-processing inequality this is a lower bound on the true KL, and it is
exact up to the tail bin; with k = 64 the tail mass is tiny. For ours the probabilities on the reference's top-k ids
are exact (Resin scores those ids as targets). For vLLM vs vLLM only each run's own top-k is known, so the bins are the
intersection of the two top-k sets plus one tail bin.

The k3 estimator (Schulman, (r - 1) - log r with r = q(x) / p(x)) uses the logprobs of the actual next token x of the
sequence, which is how an RL trainer estimates KL from sampled tokens.
"""
from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import numpy as np

TINY = 1e-30


def _binned_kl(p_bins: np.ndarray, q_bins: np.ndarray) -> np.ndarray:
    """p_bins, q_bins: [n, B] probabilities over the same bins (last bin = tail). Returns KL(p || q) per row."""
    p = np.clip(p_bins, 0.0, 1.0)
    q = np.clip(q_bins, TINY, 1.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        terms = np.where(p > 0, p * (np.log(np.clip(p, TINY, 1.0)) - np.log(q)), 0.0)
    return terms.sum(-1)


def kl_ours(ref: dict, ours: dict) -> np.ndarray:
    """Exact-support KL(vLLM || ours) per position (position 0 has no distribution -> nan)."""
    p_top = np.exp(ref["lps"].astype(np.float64))              # [n, k], -inf -> 0
    q_top = np.exp(ours["tgt_lps"].astype(np.float64))
    p_tail = np.clip(1.0 - p_top.sum(-1, keepdims=True), 0.0, 1.0)
    q_tail = np.clip(1.0 - q_top.sum(-1, keepdims=True), 0.0, 1.0)
    kl = _binned_kl(np.concatenate([p_top, p_tail], -1), np.concatenate([q_top, q_tail], -1))
    kl[0] = np.nan
    valid = np.isfinite(ref["lps"][:, 0])
    kl[~valid] = np.nan
    return kl


def kl_vllm(a: dict, b: dict) -> np.ndarray:
    """KL(A || B) on bins = (top-k of A) intersect (top-k of B), plus one tail bin."""
    n, k = a["ids"].shape
    out = np.full(n, np.nan)
    for t in range(1, n):
        ia, ib = a["ids"][t], b["ids"][t]
        if ia[0] < 0 or ib[0] < 0:
            continue
        mb = {int(x): float(y) for x, y in zip(ib, b["lps"][t]) if x >= 0}
        common = [(float(la), mb[int(x)]) for x, la in zip(ia, a["lps"][t]) if x >= 0 and int(x) in mb]
        pa = np.exp(np.array([c[0] for c in common]))
        pb = np.exp(np.array([c[1] for c in common]))
        p = np.append(pa, max(0.0, 1.0 - pa.sum()))
        q = np.append(pb, max(0.0, 1.0 - pb.sum()))
        out[t] = _binned_kl(p[None], q[None])[0]
    return out


def kl_topk(ids_a, lps_a, ids_b, lps_b) -> np.ndarray:
    """Per-position KL(A || B) on bins = (top-k of A) intersect (top-k of B), plus one tail bin."""
    return kl_vllm({"ids": np.vstack([np.full((1, ids_a.shape[1]), -1), ids_a]),
                    "lps": np.vstack([np.full((1, lps_a.shape[1]), -np.inf), lps_a])},
                   {"ids": np.vstack([np.full((1, ids_b.shape[1]), -1), ids_b]),
                    "lps": np.vstack([np.full((1, lps_b.shape[1]), -np.inf), lps_b])})[1:]


def generation_report(ref_dir: str, other: dict[int, dict], id_key: str = "ids", top_ids: str = "top_ids",
                      top_lps: str = "top_lps") -> dict:
    """Decode-path KL on the positions where both greedy histories are identical (through the first differing
    token, whose distribution still conditions on the shared history)."""
    ref = load_rows(ref_dir)
    kls, firsts, n_pos = [], [], 0
    for i, a in ref.items():
        if i not in other:
            continue
        b = other[i]
        n = min(len(a["ids"]), len(b[id_key]))
        diff = np.nonzero(a["ids"][:n] != b[id_key][:n])[0]
        first = int(diff[0]) if len(diff) else n
        upto = min(first + 1, n)
        firsts.append(first)
        kl = kl_topk(a["top_ids"][:upto], a["top_lps"][:upto], b[top_ids][:upto], b[top_lps][:upto])
        kls.append(kl)
        n_pos += upto
    allv = np.concatenate(kls) if kls else np.array([])
    return {"positions": n_pos, "rows": len(firsts), "kl": stats(allv),
            "first_divergence": {"median": float(np.median(firsts)) if firsts else None,
                                 "min": int(min(firsts)) if firsts else None,
                                 "identical_rows": int(sum(1 for f, (i, a) in zip(firsts, ref.items())
                                                           if f >= len(a["ids"])))}}


def k3(lp_ref: np.ndarray, lp_other: np.ndarray) -> np.ndarray:
    log_r = lp_other.astype(np.float64) - lp_ref.astype(np.float64)
    return np.expm1(log_r) - log_r


def stats(x: np.ndarray) -> dict:
    x = x[np.isfinite(x)]
    if not len(x):
        return {"n": 0}
    return {"n": int(len(x)), "mean": float(x.mean()), "p50": float(np.percentile(x, 50)),
            "p99": float(np.percentile(x, 99)), "max": float(x.max()),
            "frac_below_1e-5": float((x < 1e-5).mean())}


def load_rows(path: str) -> dict[int, dict]:
    return {int(Path(p).stem.removeprefix("row")): dict(np.load(p)) for p in glob.glob(f"{path}/row*.npz")}


def report(vllm_dir: str, ours_dir: str | None) -> dict:
    runs = sorted(p for p in glob.glob(f"{vllm_dir}/run_*") if Path(p).is_dir())
    ref = load_rows(runs[0])
    out = {"reference": runs[0], "rows": len(ref)}
    seqs = {}
    seq_file = Path(vllm_dir) / "sequences.json"
    if seq_file.exists():
        seqs = {s["index"]: s for s in json.loads(seq_file.read_text())}

    def split(arr_by_row, label):
        allv, prompt, gen = [], [], []
        per_row = {}
        for i, v in arr_by_row.items():
            n_prompt = int(ref[i].get("n_prompt", len(v)))
            allv.append(v)
            prompt.append(v[:n_prompt])
            gen.append(v[n_prompt:])
            per_row[seqs.get(i, {}).get("id", str(i))] = stats(v)
        return {"all": stats(np.concatenate(allv)), "prompt": stats(np.concatenate(prompt)),
                "continuation": stats(np.concatenate(gen)), "per_row": per_row}

    for other in runs[1:]:
        b = load_rows(other)
        name = Path(other).name
        kl = {i: kl_vllm(ref[i], b[i]) for i in ref if i in b}
        kk = {i: k3(ref[i]["actual"], b[i]["actual"]) for i in ref if i in b}
        top1 = np.mean(np.concatenate([(ref[i]["ids"][1:, 0] == b[i]["ids"][1:, 0]) for i in kl]))
        out[f"vllm_{Path(runs[0]).name}_vs_{name}"] = {"kl": split(kl, "kl"), "k3_actual": split(kk, "k3"),
                                                      "top1_agreement": float(top1)}
    if ours_dir:
        ours = load_rows(ours_dir)
        kl = {i: kl_ours(ref[i], ours[i]) for i in ref if i in ours}
        kk = {i: k3(ref[i]["actual"], ours[i]["actual"]) for i in ref if i in ours}
        top1 = np.mean(np.concatenate([(ref[i]["ids"][1:, 0] == ours[i]["top_ids"][1:, 0]) for i in kl]))
        tail = np.concatenate([1 - np.exp(ours[i]["tgt_lps"][1:].astype(np.float64)).sum(-1) for i in kl])
        out["ours_vs_vllm"] = {"kl": split(kl, "kl"), "k3_actual": split(kk, "k3"), "top1_agreement": float(top1),
                               "our_mass_outside_vllm_topk": stats(tail)}
    gens = sorted(p for p in glob.glob(f"{vllm_dir}/gen_*") if Path(p).is_dir())
    if gens:
        for other in gens[1:]:
            out[f"decode_vllm_{Path(gens[0]).name}_vs_{Path(other).name}"] = generation_report(gens[0], load_rows(other))
        if ours_dir:
            mine = {int(Path(p).stem.removeprefix("gen_row")): dict(np.load(p))
                    for p in glob.glob(f"{ours_dir}/gen_row*.npz")}
            if mine:
                out["decode_ours_vs_vllm"] = generation_report(gens[0], mine)
    return out


def kl_on_bins(p_lps: np.ndarray, q_lps: np.ndarray) -> np.ndarray:
    """KL(P || Q) per row on the given bins (logprobs, -inf = absent) plus one tail bin for the rest."""
    p = np.exp(p_lps.astype(np.float64))
    q = np.exp(q_lps.astype(np.float64))
    p_tail = np.clip(1.0 - p.sum(-1, keepdims=True), 0.0, 1.0)
    q_tail = np.clip(1.0 - q.sum(-1, keepdims=True), 0.0, 1.0)
    return _binned_kl(np.concatenate([p, p_tail], -1), np.concatenate([q, q_tail], -1))


def report_vs_reference(ref_dir: str, vllm_dir: str, ours_dir: str | None = None) -> dict:
    """KL(reference math || X), X = vLLM run A, vLLM run B, ours, on bins = vLLM run A's top-64 ids that X also
    scored, plus one tail bin. The reference row t scores token t+1, i.e. vLLM/ours row t+1. Only the rows the
    reference scored (short contexts)."""
    refs = {int(Path(p).stem.removeprefix("ref_row")): dict(np.load(p, allow_pickle=True))
            for p in glob.glob(f"{ref_dir}/ref_row*.npz")}
    runs = sorted(p for p in glob.glob(f"{vllm_dir}/run_*") if Path(p).is_dir())
    run_a = load_rows(runs[0])
    others = {Path(r).name: load_rows(r) for r in runs}
    if ours_dir:
        others["ours"] = load_rows(ours_dir)
    out = {"rows": sorted(refs)}
    for name, rows in others.items():
        kls, top1 = [], []
        for i, ref in refs.items():
            if i not in rows or i not in run_a:
                continue
            n = len(ref["tokens"])
            p = ref["at_lps"][: n - 1].astype(np.float64)          # reference on A's ids, tokens 1..n-1
            ids_a = run_a[i]["ids"][1:n]
            if name == "ours":
                q = rows[i]["tgt_lps"][1:n].astype(np.float64)    # ours scored exactly A's ids
                top1.append(rows[i]["top_ids"][1:n, 0] == ref["top_ids"][: n - 1, 0])
            else:
                ids_x, lps_x = rows[i]["ids"][1:n], rows[i]["lps"][1:n]
                q = np.full(ids_a.shape, -np.inf)
                for t in range(len(ids_a)):
                    known = {int(x): float(y) for x, y in zip(ids_x[t], lps_x[t]) if x >= 0}
                    q[t] = [known.get(int(x), -np.inf) for x in ids_a[t]]
                p = np.where(np.isfinite(q), p, -np.inf)             # bins both sides know; the rest is tail
                top1.append(ids_x[:, 0] == ref["top_ids"][: n - 1, 0])
            kls.append(kl_on_bins(p, q))
        out[f"reference_vs_{name}"] = {**(stats(np.concatenate(kls)) if kls else {"n": 0}),
                                       "top1_agreement": float(np.mean(np.concatenate(top1))) if top1 else None}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--vllm", required=True)
    ap.add_argument("--ours")
    ap.add_argument("--out")
    a = ap.parse_args()
    r = report(a.vllm, a.ours)
    text = json.dumps(r, indent=1)
    print(text[:6000])
    if a.out:
        Path(a.out).write_text(text)


if __name__ == "__main__":
    main()
