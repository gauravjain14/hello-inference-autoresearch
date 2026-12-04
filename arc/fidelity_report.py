"""Where does a candidate's KL against the reference come from? Per position, with evidence.

Reads a reference job's artifacts (oracle/ = pass A, oracle_b/ = pass B, the reference against itself) and a resin
job's artifacts (fidelity/ = Resin's per-row scores of the same ids), and reports:
  - KL k3 / top-K KL / top-1 for A-vs-B (the band) and A-vs-Resin, per position class and per hypothesis bucket
  - the positions that dominate A-vs-Resin, decoded, with their context and all three logprobs

    /home/gaurav/anaconda3/bin/python -m arc.fidelity_report runs/lanep-fid/artifacts/reference \
        runs/lanep-fid/artifacts/resin [--top 25] [--json out.json]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "infra" / "launcher"))
import fidelity  # noqa: E402


def _tok(meta: dict):
    try:
        from huggingface_hub import hf_hub_download
        from tokenizers import Tokenizer
        path = meta.get("model_path", "")
        repo = "openai/gpt-oss-20b"
        rev = path.rstrip("/").split("/")[-1] if "/snapshots/" in path else None
        return Tokenizer.from_file(hf_hub_download(repo, "tokenizer.json", revision=rev, token=False))
    except Exception:  # noqa: BLE001
        return None


def buckets(ref: dict, base_vocab: int) -> dict[str, np.ndarray]:
    tok = ref["tokens"]
    n = len(tok)
    n_prompt = int(ref["n_prompt"])
    ctrl = tok >= base_vocab
    after_ctrl = np.zeros(n, bool)
    after_ctrl[1:] = ctrl[:-1]
    pos = np.arange(n)
    lp = ref["actual"].astype(np.float64)
    return {"control": ctrl, "after_control": after_ctrl & ~ctrl, "early(<32)": pos < 32,
            "prompt": (pos < n_prompt) & ~ctrl, "continuation": (pos >= n_prompt) & ~ctrl,
            "pos>=4096": pos >= 4096, "ref_lp<-10": lp < -10, "ref_lp in [-10,-3)": (lp >= -10) & (lp < -3),
            "ref_lp>=-3": lp >= -3}


def stats(ms: list[dict], sels: list[np.ndarray]) -> dict:
    cat = {k: np.concatenate([m[k][s] for m, s in zip(ms, sels)]) for k in ("k3", "kl", "top1", "dlp")}
    f = {k: v[np.isfinite(v)] for k, v in cat.items()}
    return {"n": int(len(f["k3"])), "k3_mean": float(f["k3"].mean()) if len(f["k3"]) else None,
            "k3_sum_share": None, "kl_topk_mean": float(f["kl"].mean()) if len(f["kl"]) else None,
            "top1": float(f["top1"].mean()) if len(f["top1"]) else None,
            "dlp_mean": float(f["dlp"].mean()) if len(f["dlp"]) else None,
            "k3_sum": float(f["k3"].sum()) if len(f["k3"]) else 0.0}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("reference")
    ap.add_argument("resin")
    ap.add_argument("--top", type=int, default=25)
    ap.add_argument("--json")
    a = ap.parse_args()
    rd, cd = Path(a.reference), Path(a.resin)
    meta = json.load(open(rd / "oracle.json"))
    base_vocab = int(meta.get("base_vocab") or 199998)
    tok = _tok(meta)
    rows = []
    for row in meta["rows"]:
        i = row["index"]
        ref = dict(np.load(rd / "oracle" / f"row{i}.npz"))
        b = dict(np.load(rd / "oracle_b" / f"row{i}.npz")) if (rd / "oracle_b" / f"row{i}.npz").exists() else None
        c = dict(np.load(cd / "fidelity" / f"row{i}.npz")) if (cd / "fidelity" / f"row{i}.npz").exists() else None
        rows.append((row, ref, b, c))
    report: dict = {"rows": len(rows), "base_vocab": base_vocab, "buckets": {}}
    names = list(buckets(rows[0][1], base_vocab))
    for side in ("B (reference A/B)", "Resin"):
        ms, bsel = [], {k: [] for k in names}
        for row, ref, b, c in rows:
            other = (fidelity.b_as_candidate(ref, b) if b is not None else None) if side.startswith("B") else c
            if other is None:
                continue
            ms.append(fidelity.row_metrics(ref, other))
            for k, v in buckets(ref, base_vocab).items():
                bsel[k].append(v)
        if not ms:
            continue
        total = stats(ms, [np.ones(len(m["k3"]), bool) for m in ms])
        out = {"all": total}
        for k in names:
            st = stats(ms, bsel[k])
            st["k3_sum_share"] = round(st["k3_sum"] / total["k3_sum"], 3) if total["k3_sum"] else None
            out[k] = st
        report["buckets"][side] = out
    # the positions that dominate Resin's k3
    worst = []
    for row, ref, b, c in rows:
        if c is None:
            continue
        m = fidelity.row_metrics(ref, c)
        for t in np.argsort(-np.nan_to_num(m["k3"], nan=-1))[: a.top]:
            if not np.isfinite(m["k3"][t]):
                continue
            ctx = ref["tokens"][max(0, t - 12): t].tolist()
            worst.append({"row": row["id"], "t": int(t), "n_prompt": int(ref["n_prompt"]), "k3": float(m["k3"][t]),
                          "token": int(ref["tokens"][t]),
                          "text": tok.decode([int(ref["tokens"][t])], skip_special_tokens=False) if tok else None,
                          "context": tok.decode(ctx, skip_special_tokens=False) if tok else ctx,
                          "lp_ref_a": float(ref["actual"][t]),
                          "lp_ref_b": float(b["actual"][t]) if b is not None else None,
                          "lp_resin": float(c["actual"][t]),
                          "ref_top1": int(ref["ids"][t, 0]), "resin_top1": int(c["top_ids"][t, 0]),
                          "ref_top1_text": tok.decode([int(ref["ids"][t, 0])], skip_special_tokens=False) if tok else None,
                          "resin_top1_text": tok.decode([int(c["top_ids"][t, 0])], skip_special_tokens=False) if tok else None})
    worst.sort(key=lambda w: -w["k3"])
    report["worst"] = worst[: a.top]
    if a.json:
        Path(a.json).write_text(json.dumps(report, indent=1))
    for side, out in report["buckets"].items():
        print(f"\n== {side} vs reference pass A")
        print(f"{'bucket':22s} {'n':>7s} {'k3 mean':>10s} {'k3 share':>9s} {'topK KL':>10s} {'top-1':>7s} {'|dlp|':>7s}")
        for k, st in out.items():
            f = lambda v, p=3: "-" if v is None else (f"{v:.2e}" if p == "e" else f"{v:.{p}f}")  # noqa: E731
            print(f"{k:22s} {st['n']:7d} {f(st['k3_mean'], 'e'):>10s} {f(st['k3_sum_share']):>9s} "
                  f"{f(st['kl_topk_mean'], 'e'):>10s} {f(st['top1']):>7s} {f(st['dlp_mean']):>7s}")
    print(f"\n== top {len(report['worst'])} positions by Resin k3")
    for w in report["worst"]:
        print(f"{w['row']:>10s} t={w['t']:<6d}(prompt {w['n_prompt']}) k3={w['k3']:9.2f} tok={w['token']} "
              f"{json.dumps(w['text'])} lp A/B/resin={w['lp_ref_a']:.2f}/{w['lp_ref_b'] if w['lp_ref_b'] is None else round(w['lp_ref_b'], 2)}/"
              f"{w['lp_resin']:.2f} top1 ref={json.dumps(w['ref_top1_text'])} resin={json.dumps(w['resin_top1_text'])}"
              f" | ...{json.dumps(w['context'])[-80:]}")


if __name__ == "__main__":
    main()
