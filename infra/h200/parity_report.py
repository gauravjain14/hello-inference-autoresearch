"""Compare Resin-on-H200 parity outputs with the vLLM oracle (CPU only, local).

  python -m infra.h200.parity_report ORACLE.json RUN_DIR [--out report.json]

RUN_DIR holds parity_driver*.json from arc_v41_harness.run_parity. For each oracle row:
  * prompt positions (teacher forced on the oracle's own prompt_ids): mean |logprob(ours) - logprob(vLLM)| of the
    actual next token, and top-1 agreement (our argmax == vLLM's rank-1 token);
  * vLLM's greedy continuation, teacher forced when its token ids are recoverable: the same two metrics, where
    vLLM's top-1 is the generated token itself;
  * our greedy generation (real speculative verification): number of leading tokens equal to vLLM's.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


def _vllm_prompt(entry, token_id):
    """vLLM prompt_logprobs entry -> (logprob of the actual token, rank-1 token id)."""
    if entry is None:
        return None, None
    actual = entry.get(str(token_id))
    top = None
    for key, value in entry.items():
        if isinstance(value, dict) and value.get("rank") == 1:
            top = int(key)
    if top is None and actual is not None and actual.get("rank") == 1:
        top = token_id
    return (None if actual is None else actual["logprob"]), top


def compare(oracle_rows, ours_by_index, tokenizer=None):
    rows, totals = [], {"prompt_abs": 0.0, "prompt_n": 0, "prompt_top1": 0, "prompt_top1_n": 0,
                        "gen_abs": 0.0, "gen_n": 0, "gen_top1": 0, "gen_match_total": 0, "gen_len_total": 0}
    for index, oracle in enumerate(oracle_rows):
        ours = ours_by_index.get(index)
        if ours is None:
            rows.append({"index": index, "id": oracle.get("id"), "missing": True})
            continue
        prompt = oracle["prompt_ids"]
        forced = ours["forced_logprobs"]
        top1 = ours["forced_top1"]
        p_abs, p_n, p_top, p_top_n, worst = 0.0, 0, 0, 0, (0.0, None)
        plp = oracle.get("prompt_logprobs") or []
        for i in range(1, min(len(prompt), len(plp))):
            v_lp, v_top = _vllm_prompt(plp[i], prompt[i])
            o_lp = forced[i] if i < len(forced) else None
            if v_lp is not None and o_lp is not None and math.isfinite(v_lp) and math.isfinite(o_lp):
                d = abs(o_lp - v_lp)
                p_abs += d
                p_n += 1
                if d > worst[0]:
                    worst = (d, i)
            if v_top is not None and i < len(top1) and top1[i] is not None:
                p_top_n += 1
                p_top += int(top1[i][0] == v_top)
        # vLLM greedy continuation, teacher forced.
        g_abs, g_n, g_top = 0.0, 0, 0
        vlp = (oracle.get("logprobs") or {}).get("token_logprobs") or []
        gen_ids = ours.get("vllm_gen_ids")
        if gen_ids:
            base = len(prompt)
            for j, tok in enumerate(gen_ids):
                pos = base + j
                if pos < len(forced) and forced[pos] is not None and j < len(vlp) and vlp[j] is not None:
                    g_abs += abs(forced[pos] - vlp[j])
                    g_n += 1
                    g_top += int(top1[pos] is not None and top1[pos][0] == tok)
        # Greedy match length (our generation vs vLLM's).
        ours_ids = ours.get("greedy_ids") or []
        if gen_ids:
            match = 0
            for a, b in zip(ours_ids, gen_ids):
                if a != b:
                    break
                match += 1
            v_len = len(gen_ids)
        else:
            vt = (oracle.get("logprobs") or {}).get("tokens") or []
            ours_tok = [tokenizer.decode([t], skip_special_tokens=False) for t in ours_ids] if tokenizer else []
            match = 0
            for a, b in zip(ours_tok, vt):
                if a != b:
                    break
                match += 1
            v_len = len(vt)
        row = {"index": index, "id": oracle.get("id"), "n_prompt": len(prompt),
               "prompt_mean_abs_dlp": p_abs / max(p_n, 1), "prompt_n": p_n,
               "prompt_top1_agree": p_top / max(p_top_n, 1), "prompt_top1_n": p_top_n,
               "prompt_worst": {"abs": worst[0], "pos": worst[1]},
               "gen_forced_mean_abs_dlp": g_abs / max(g_n, 1) if g_n else None, "gen_forced_n": g_n,
               "gen_forced_top1_agree": g_top / g_n if g_n else None, "gen_reason": ours.get("gen_reason"),
               "greedy_match": match, "vllm_gen_len": v_len, "ours_gen_len": len(ours_ids),
               "greedy_full_match": match == v_len == len(ours_ids),
               "ours_text_head": (ours.get("greedy_text") or "")[:160], "vllm_text_head": oracle.get("text", "")[:160]}
        rows.append(row)
        totals["prompt_abs"] += p_abs
        totals["prompt_n"] += p_n
        totals["prompt_top1"] += p_top
        totals["prompt_top1_n"] += p_top_n
        totals["gen_abs"] += g_abs
        totals["gen_n"] += g_n
        totals["gen_top1"] += g_top
        totals["gen_match_total"] += match
        totals["gen_len_total"] += v_len
    present = [r for r in rows if not r.get("missing")]
    summary = {
        "rows": len(oracle_rows), "rows_compared": len(present),
        "prompt_tokens": totals["prompt_n"],
        "prompt_mean_abs_dlogprob": totals["prompt_abs"] / max(totals["prompt_n"], 1),
        "prompt_top1_agreement": totals["prompt_top1"] / max(totals["prompt_top1_n"], 1),
        "gen_forced_tokens": totals["gen_n"],
        "gen_forced_mean_abs_dlogprob": totals["gen_abs"] / max(totals["gen_n"], 1) if totals["gen_n"] else None,
        "gen_forced_top1_agreement": totals["gen_top1"] / totals["gen_n"] if totals["gen_n"] else None,
        "greedy_match_tokens": totals["gen_match_total"], "greedy_vllm_tokens": totals["gen_len_total"],
        "greedy_rows_full_match": sum(1 for r in present if r["greedy_full_match"]),
        "greedy_match_median": sorted(r["greedy_match"] for r in present)[len(present) // 2] if present else None,
    }
    return summary, rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("oracle")
    ap.add_argument("run_dir")
    ap.add_argument("--out")
    ap.add_argument("--tokenizer")
    a = ap.parse_args()
    oracle = json.load(open(a.oracle))
    ours = {}
    for path in sorted(Path(a.run_dir).glob("parity_driver*.json")):
        for rec in json.load(open(path)):
            ours[rec["index"]] = rec
    tok = None
    if a.tokenizer:
        from tokenizers import Tokenizer
        tok = Tokenizer.from_file(a.tokenizer)
    summary, rows = compare(oracle, ours, tok)
    print(json.dumps(summary, indent=1))
    for r in rows:
        print(json.dumps({k: v for k, v in r.items() if not k.endswith("_head")}))
    if a.out:
        json.dump({"summary": summary, "rows": rows}, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
