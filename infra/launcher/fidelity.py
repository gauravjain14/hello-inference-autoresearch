"""Fidelity of a candidate engine against the reference oracle on identical token ids (numpy only).

Reference rows (from the `reference` job): ids [n, K] (rank order), lps [n, K], actual [n], tokens [n], n_prompt.
Candidate rows (from the `resin` job): actual [n], top_ids [n, K], tgt_lps [n, K] = the candidate's logprobs of the
reference's top-K ids at each position (Resin's prompt_target_logprobs), so the KL support is exact up to one tail bin.

Reported, per lane A's protocol (infra/h200/kl_report.py):
  kl_k3_*   Schulman's k3 estimator (r - 1) - log r, r = q(x)/p(x), on the actual next token x of each sequence (the
            prompt tokens and the reference's greedy continuation). This is the gate metric ("KL k3 < threshold").
  kl_topk_* KL(p_ref || q) binned over the reference's top-K ids plus one tail bin (a lower bound on the true KL).
"""
from __future__ import annotations

import numpy as np

TINY = 1e-30


def _binned_kl(p_bins: np.ndarray, q_bins: np.ndarray) -> np.ndarray:
    p = np.clip(p_bins, 0.0, 1.0)
    q = np.clip(q_bins, TINY, 1.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        terms = np.where(p > 0, p * (np.log(np.clip(p, TINY, 1.0)) - np.log(q)), 0.0)
    return terms.sum(-1)


def row_metrics(ref: dict, ours: dict) -> dict[str, np.ndarray]:
    n = len(ref["tokens"])
    p_top = np.exp(ref["lps"].astype(np.float64))
    q_top = np.exp(ours["tgt_lps"].astype(np.float64))
    p_tail = np.clip(1.0 - p_top.sum(-1, keepdims=True), 0.0, 1.0)
    q_tail = np.clip(1.0 - q_top.sum(-1, keepdims=True), 0.0, 1.0)
    kl = _binned_kl(np.concatenate([p_top, p_tail], -1), np.concatenate([q_top, q_tail], -1))
    valid = np.isfinite(ref["lps"][:, 0]) & np.isfinite(ours["tgt_lps"][:, 0])
    valid[0] = False
    kl[~valid] = np.nan
    lp_ref = ref["actual"].astype(np.float64)
    lp_ours = ours["actual"].astype(np.float64)
    ok = np.isfinite(lp_ref) & np.isfinite(lp_ours)
    ok[0] = False
    log_r = np.where(ok, lp_ours - lp_ref, np.nan)
    k3 = np.expm1(log_r) - log_r
    dlp = np.abs(log_r)
    top1 = np.where(valid, (ref["ids"][:, 0] == ours["top_ids"][:, 0]).astype(np.float64), np.nan)
    return {"kl": kl, "k3": k3, "dlp": dlp, "top1": top1}


def _stats(x: np.ndarray) -> dict:
    x = x[np.isfinite(x)]
    if not len(x):
        return {"n": 0, "mean": None, "p99": None, "max": None}
    return {"n": int(len(x)), "mean": float(x.mean()), "p99": float(np.percentile(x, 99)), "max": float(x.max())}


def summarize(pairs: list[tuple[dict, dict]], threshold: float) -> dict:
    parts = [row_metrics(r, o) for r, o in pairs]
    # the reference's own greedy continuation only (positions >= n_prompt): the tokens the reference chose
    cont = []
    for (r, _), m in zip(pairs, parts):
        n_prompt = int(r.get("n_prompt", 0))
        cont.append({k: v[n_prompt:] for k, v in m.items()})
    if not parts:
        return {"error": "no rows scored", "pass": False}
    cat = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    k3, kl = _stats(cat["k3"]), _stats(cat["kl"])
    dlp = cat["dlp"][np.isfinite(cat["dlp"])]
    top1 = cat["top1"][np.isfinite(cat["top1"])]
    out = {
        "mean_abs_dlogprob": float(dlp.mean()) if len(dlp) else None,
        "top1_agree": float(top1.mean()) if len(top1) else None,
        "kl_k3_mean": k3["mean"], "kl_k3_p99": k3["p99"], "kl_k3_max": k3["max"],
        "kl_k3_clipped_mean": (float(np.minimum(cat["k3"][np.isfinite(cat["k3"])], K3_CLIP).mean()) if k3["n"] else None),
        "kl_topk_mean": kl["mean"], "kl_topk_p99": kl["p99"], "kl_topk_max": kl["max"],
        "tokens": k3["n"], "rows": len(pairs), "threshold": threshold,
        # positions the reference scored and the candidate gave NaN for: left out of every mean above, so counted here
        "nan_positions": int(sum((np.isfinite(r["actual"][1:]) & np.isnan(o["actual"][1:])).sum() for r, o in pairs)),
        "method": ("kl_k3 = Schulman k3 on the actual next token of each oracle sequence (prompt + reference greedy "
                   "continuation, teacher-forced on identical ids); kl_topk = KL(ref||ours) binned over the "
                   "reference's top-K ids + 1 tail bin, our side scored exactly via Resin prompt_target_logprobs"),
    }
    if cont:
        cc = {k: np.concatenate([p[k] for p in cont]) for k in cont[0]}
        c3, ck = _stats(cc["k3"]), _stats(cc["kl"])
        t1 = cc["top1"][np.isfinite(cc["top1"])]
        out["continuation"] = {"tokens": c3["n"], "kl_k3_mean": c3["mean"], "kl_k3_p99": c3["p99"],
                               "kl_k3_max": c3["max"], "kl_topk_mean": ck["mean"], "kl_topk_p99": ck["p99"],
                               "top1_agree": float(t1.mean()) if len(t1) else None}
    out["pass"] = out["kl_k3_mean"] is not None and out["kl_k3_mean"] < threshold
    return out


# ---- position classes and the reference's own A/B band ----------------------------------------------------------
CLASSES = ("control", "prompt", "long_prompt", "continuation")
LONG = 2048  # prompts at least this long are their own class (long raw documents behave unlike chat turns)


def classes(tokens: np.ndarray, n_prompt: int, base_vocab: int | None) -> np.ndarray:
    """Per position t (the token being predicted is tokens[t]): control (an added/special token, e.g. harmony's
    <|start|>, <|message|>), prompt (text before the generation), continuation (the reference's own greedy text)."""
    n = len(tokens)
    out = np.where(np.arange(n) < n_prompt, "long_prompt" if n_prompt >= LONG else "prompt",
                   "continuation").astype(object)
    if base_vocab:
        out[np.asarray(tokens) >= base_vocab] = "control"
    return out


# k3 = r - 1 - log r is unbounded where the candidate gives the actual token far more mass than the reference (r = q/p
# large). On the continuation the actual token is the reference's own choice, so p is never tiny; on teacher-forced prompt
# text it can be (Inkling, 2026-12-03: 36 of 33,139 positions of a long document where vLLM gave the document's own token
# -14 nats (median) and Resin -6 took the long-prompt k3 mean to 3.1e4 with p99 2.8, while both engines scored the
# document alike, -4.707 and -4.716 nats per token). So each class also reports k3 clipped per position at K3_CLIP, its p99,
# and its worst positions by name; the band check compares clipped means.
K3_CLIP = 10.0
WORST = 5  # positions named per class


def by_class(pairs: list[tuple[dict, dict]], base_vocab: int | None, ids: list[str] | None = None) -> dict:
    """Mean k3 (raw and clipped at K3_CLIP), its p99, top-K KL, top-1 agreement per position class (and how many
    positions), and each class's WORST positions by k3: row, position, token, both engines' logprobs of it and top-1s.
    `ids`: the rows' names (default their index)."""
    acc: dict[str, dict[str, list]] = {c: {"k3": [], "kl": [], "top1": [], "dlp": []} for c in CLASSES}
    worst: dict[str, list] = {c: [] for c in CLASSES}
    for k, (ref, ours) in enumerate(pairs):
        m = row_metrics(ref, ours)
        cl = classes(ref["tokens"], int(ref.get("n_prompt", 0)), base_vocab)
        for c in CLASSES:
            sel = cl == c
            for key in acc[c]:
                acc[c][key].append(m[key][sel])
            pos = np.where(sel & np.isfinite(m["k3"]))[0]
            for t in pos[np.argsort(-m["k3"][pos])[:WORST]]:
                worst[c].append({"row": ids[k] if ids else str(k), "pos": int(t), "token": int(ref["tokens"][t]),
                                 "k3": float(m["k3"][t]), "ref_lp": float(ref["actual"][t]),
                                 "ours_lp": float(ours["actual"][t]), "ref_top1": int(ref["ids"][t, 0]),
                                 "ours_top1": int(ours["top_ids"][t, 0])})
    out = {}
    for c, d in acc.items():
        cat = {k: np.concatenate(v) if v else np.array([]) for k, v in d.items()}
        f = {k: v[np.isfinite(v)] for k, v in cat.items()}
        k3 = f["k3"]
        out[c] = {"n": int(len(k3)),
                  "kl_k3_mean": float(k3.mean()) if len(k3) else None,
                  "kl_k3_clipped_mean": float(np.minimum(k3, K3_CLIP).mean()) if len(k3) else None,
                  "kl_k3_p99": float(np.percentile(k3, 99)) if len(k3) else None,
                  "k3_over_clip": int((k3 > K3_CLIP).sum()),
                  "kl_topk_mean": float(f["kl"].mean()) if len(f["kl"]) else None,
                  "top1_agree": float(f["top1"].mean()) if len(f["top1"]) else None,
                  "mean_abs_dlogprob": float(f["dlp"].mean()) if len(f["dlp"]) else None,
                  "worst": sorted(worst[c], key=lambda w: -w["k3"])[:WORST], "k3_clip": K3_CLIP}
    return out


def b_as_candidate(ref: dict, b: dict) -> dict:
    """The reference's second pass in the candidate's shape: its logprob of each of A's top-K ids where B ranked that
    id in its own top-K (the rest fall into the tail bin, so the KL stays a lower bound)."""
    n, k = ref["ids"].shape
    tgt = np.full((n, k), -np.inf, dtype=np.float32)
    for t in range(n):
        m = {int(i): float(lp) for i, lp in zip(b["ids"][t], b["lps"][t]) if i >= 0}
        for j, i in enumerate(ref["ids"][t]):
            if i >= 0 and int(i) in m:
                tgt[t, j] = m[int(i)]
    return {"actual": b["actual"], "top_ids": b["ids"], "tgt_lps": tgt}


def ab_band(oracle_dir: str) -> dict | None:
    """The reference against itself (oracle/ vs oracle_b/): the band a candidate must stay inside, per class."""
    import json
    import os
    meta = json.load(open(f"{oracle_dir}/oracle.json"))
    if not os.path.isdir(f"{oracle_dir}/oracle_b"):
        return None
    pairs = []
    for row in meta["rows"]:
        fb = f"{oracle_dir}/oracle_b/row{row['index']}.npz"
        if not os.path.exists(fb):
            continue
        ref = dict(np.load(f"{oracle_dir}/oracle/row{row['index']}.npz"))
        pairs.append((ref, b_as_candidate(ref, dict(np.load(fb)))))
    if not pairs:
        return None
    out = summarize(pairs, 1.0)
    return {"overall": {k: out.get(k) for k in ("kl_k3_mean", "kl_topk_mean", "top1_agree", "mean_abs_dlogprob",
                                                "tokens")},
            "by_class": by_class(pairs, meta.get("base_vocab")), "rows": len(pairs),
            "method": "the reference re-scored the same sequences on a fresh server, all rows concurrently"}


# ---- the practical merge gate (lead, 2026-12-02 04:25; PLAN.md "Merge gate, practical definition") ---------------
SHORT_MAX = 8192  # rows of at most this many tokens are scored by top-K KL; longer rows by top-1 agreement
FAILS_ACC = 0.20  # a row the model itself fails on (next-token accuracy over its prompt below this, in both engines)


def _prompt_acc(ref: dict, top_ids: np.ndarray) -> float:
    n = int(ref.get("n_prompt", 0))
    if n < 2:
        return 1.0
    return float((top_ids[1:n, 0] == ref["tokens"][1:n]).mean())


def practical(pairs: list[tuple[dict, dict]], ids: list[str] | None = None) -> dict:
    """Top-K KL on short rows (the primary fidelity number), top-1 agreement on long rows; rows the model fails on in
    both engines are reported separately, not averaged in."""
    short, long_, excluded = [], [], []
    for k, (ref, ours) in enumerate(pairs):
        rid = ids[k] if ids else str(k)
        ra, oa = _prompt_acc(ref, ref["ids"]), _prompt_acc(ref, ours["top_ids"])
        if ra < FAILS_ACC and oa < FAILS_ACC:
            excluded.append({"row": rid, "tokens": int(len(ref["tokens"])), "ref_prompt_acc": round(ra, 3),
                             "ours_prompt_acc": round(oa, 3)})
            continue
        (short if len(ref["tokens"]) <= SHORT_MAX else long_).append((rid, row_metrics(ref, ours)))

    def agg(rows):
        if not rows:
            return None
        kl = np.concatenate([m["kl"] for _, m in rows])
        t1 = np.concatenate([m["top1"] for _, m in rows])
        kl, t1 = kl[np.isfinite(kl)], t1[np.isfinite(t1)]
        return {"rows": len(rows), "tokens": int(len(t1)), "kl_topk_mean": float(kl.mean()) if len(kl) else None,
                "top1_agree": float(t1.mean()) if len(t1) else None}
    return {"short": agg(short), "long": agg(long_), "excluded": excluded,
            "rule": f"short = rows <= {SHORT_MAX} tokens (top-K KL), long = longer rows (top-1); rows whose prompt "
                    f"next-token accuracy is below {FAILS_ACC} in both engines are excluded and listed"}


def practical_from_dirs(oracle_dir: str, rows_dir: str) -> dict:
    """The same, offline, from a reference's oracle/ and a candidate's saved per-row scores."""
    import json
    meta = json.load(open(f"{oracle_dir}/oracle.json"))
    pairs, ids = [], []
    for row in meta["rows"]:
        import os
        f = f"{rows_dir}/row{row['index']}.npz"
        if os.path.exists(f):
            pairs.append((dict(np.load(f"{oracle_dir}/oracle/row{row['index']}.npz")), dict(np.load(f))))
            ids.append(row["id"])
    return practical(pairs, ids)
