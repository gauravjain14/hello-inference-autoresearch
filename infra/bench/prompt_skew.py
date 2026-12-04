"""Why ranks wait in DeepSeek's MoE all-to-all: per-rank attribution of the wait from the profile recorder's per-rank
files of one window (P-skew2: a 4,096-token prompt chunk at depth; also works on decode windows).

Each MoE layer is dispatch -> sanitize -> local experts -> combine. All ranks leave a collective together, so the
ranks' clocks are aligned on collective ends (arc/comm_skew.offsets). Then, per layer:
  dispatch wait   a rank's dispatch+sanitize interval union minus the shortest union over ranks (the transfer); the
                  rank with the shortest union arrived last. Its lateness comes from the segment since the previous
                  layer's combine ended (attention, indexer, hyper-connections, dense projections, the CP all-gather,
                  glue) and from GPU idle in that segment (host lag: prefill runs eager).
  combine wait    a rank's combine minus the shortest over ranks; the last arriver's lateness comes from its local
                  experts (Humming), i.e. expert-load imbalance.
For each layer the last arriver's excess over the median rank, by category, is the wait it caused; summed over layers
that attributes the waiting to: expert imbalance, each pre-MoE category, and host idle.

    python -m infra.bench.prompt_skew FOLDER K        (FOLDER holds prof_K_rank*.json.gz)
"""
from __future__ import annotations

import json
import re
import statistics
import sys
from pathlib import Path

from arc import comm_skew

CATEGORIES = [
    ("experts", re.compile(r"humming", re.I)),
    ("hc", re.compile(r"_hc_")),
    ("attention_indexer", re.compile(r"sparse_attn|mqa_logits|topk|dequantize_and_gather|_lookup|_rope|indexer|attn",
                                     re.I)),
    ("dense", re.compile(r"nvjet|_dequant_weight|_fake_quant|deep_gemm|gemm|_block32", re.I)),
    ("cp_allgather", re.compile(r"AllGather", re.I)),
    ("a2a", re.compile(r"moeA2A")),
]
DISPATCH, SANITIZE, COMBINE = "moeA2ADispatchKernel", "moeA2ASanitizeExpertIds", "moeA2ACombineKernel"


def category(name: str) -> str:
    for cat, rx in CATEGORIES:
        if rx.search(name):
            return cat
    return "other"


def _kernels(rec: dict, offset: int) -> list[tuple[int, int, str]]:
    names, seen, out = rec["names"], set(), []
    for start, dur, idx, *_ in sorted(rec["kernels"]):
        key = (start, dur)
        if key in seen:  # the recorder lists some NCCL kernels twice (allGatherSingleImpl)
            continue
        seen.add(key)
        out.append((start - offset, start - offset + dur, names[idx]))
    return out


def _union(intervals: list[tuple[int, int]]) -> int:
    total, end = 0, None
    for a, b in sorted(intervals):
        if end is None or a > end:
            total += b - a
            end = b
        elif b > end:
            total += b - end
            end = b
    return total


def attribute(recs: dict[int, dict]) -> dict:
    ranks = sorted(recs)
    per = {r: comm_skew.instances(recs[r]) for r in ranks}
    off = comm_skew.offsets(per, ranks)
    ks = {r: _kernels(recs[r], off[r]) for r in ranks}

    def find(r, needle):
        return [k for k in ks[r] if needle in k[2]]

    disp, san, comb = ({r: find(r, n) for r in ranks} for n in (DISPATCH, SANITIZE, COMBINE))
    layers = min(min(len(disp[r]), len(comb[r]), len(san[r])) for r in ranks)
    if any(len(disp[r]) != layers or len(comb[r]) != layers for r in ranks):
        print("warning: unequal MoE layer counts per rank", {r: (len(disp[r]), len(comb[r])) for r in ranks},
              file=sys.stderr)
    out = {"ranks": ranks, "layers": layers, "clock_offsets_us": {r: off[r] / 1e3 for r in ranks},
           "dispatch_wait_ms": {r: 0.0 for r in ranks}, "combine_wait_ms": {r: 0.0 for r in ranks},
           "dispatch_transfer_ms": 0.0, "combine_transfer_ms": 0.0,
           "caused_by": {}, "last_arriver_count": {"dispatch": {r: 0 for r in ranks}, "combine": {r: 0 for r in ranks}}}

    def segment(r, a, b):
        """Kernel time by category and GPU idle on rank r within [a, b)."""
        cats, iv = {}, []
        for s, e, n in ks[r]:
            if e <= a or s >= b:
                continue
            s, e = max(s, a), min(e, b)
            cats[category(n)] = cats.get(category(n), 0) + (e - s)
            iv.append((s, e))
        cats["idle"] = (b - a) - _union(iv)
        return cats

    caused = {}
    for i in range(layers):
        u = {r: _union([(disp[r][i][0], disp[r][i][1]), (san[r][i][0], san[r][i][1])]) for r in ranks}
        c = {r: comb[r][i][1] - comb[r][i][0] for r in ranks}
        ut, ct = min(u.values()), min(c.values())
        out["dispatch_transfer_ms"] += ut / 1e6
        out["combine_transfer_ms"] += ct / 1e6
        for r in ranks:
            out["dispatch_wait_ms"][r] += (u[r] - ut) / 1e6
            out["combine_wait_ms"][r] += (c[r] - ct) / 1e6
        # who arrived last, and why: segments before dispatch (since the previous combine ended) and before combine
        late_d = min(ranks, key=lambda r: u[r])
        late_c = min(ranks, key=lambda r: c[r])
        out["last_arriver_count"]["dispatch"][late_d] += 1
        out["last_arriver_count"]["combine"][late_c] += 1
        pre = {r: segment(r, comb[r][i - 1][1] if i else ks[r][0][0], disp[r][i][0]) for r in ranks}
        exp = {r: segment(r, san[r][i][1], comb[r][i][0]) for r in ranks}
        # the wait the late rank caused on the others = its excess over the median, by category
        for where, seg, late in (("pre_dispatch", pre, late_d), ("pre_combine", exp, late_c)):
            cats = set().union(*(seg[r].keys() for r in ranks))
            for cat in cats:
                med = statistics.median(seg[r].get(cat, 0) for r in ranks)
                caused.setdefault(where, {}).setdefault(cat, 0.0)
                caused[where][cat] += max(0.0, seg[late].get(cat, 0) - med) / 1e6
    out["caused_by"] = {w: {k: round(v, 3) for k, v in sorted(d.items(), key=lambda kv: -kv[1])} for w, d in caused.items()}
    for k in ("dispatch_wait_ms", "combine_wait_ms"):
        out[k] = {r: round(v, 3) for r, v in out[k].items()}
    out["dispatch_transfer_ms"] = round(out["dispatch_transfer_ms"], 3)
    out["combine_transfer_ms"] = round(out["combine_transfer_ms"], 3)
    return out


def main(argv: list[str] | None = None) -> int:
    argv = argv if argv is not None else sys.argv[1:]
    folder, k = Path(argv[0]), int(argv[1])
    print(json.dumps(attribute(comm_skew.load(folder, k)), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
