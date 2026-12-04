"""Which kernels make the all-reduce skew in B-1's decode windows: per all-reduce instance, each rank's compute
before it by kernel name (durations only, no cross-rank clock), the slowest rank's excess over the mean, summed."""
import sys, json, re, statistics as st
from collections import defaultdict
sys.path.insert(0, "/home/gaurav/Work/Compilers/autoresearch-claude-v2-comm")
from pathlib import Path
from arc import comm_skew as cs
D = Path("/tmp/claude-1000/-home-gaurav-Work-Compilers-sglang-serving/ff49bdd5-f607-4d2d-80f2-2ee88c5ba5d1/scratchpad/b1raw")
GROUPS = (("attention k1", r"k1_|_k1"), ("indexer", r"indexer|mqa_logits|topk|_mask_candidates"),
          ("hyper-connections", r"_hc_|mhc|hc_transition"), ("experts", r"humming|moe_fused|_plan_expert|route|expert"),
          ("gemm", r"gemm|nvjet|cutlass|block32|cublas"), ("attention other", r"flash|mla|attn"))
def group(n):
    for g, rx in GROUPS:
        if re.search(rx, n, re.I): return g
    return "other"
STEPS = 40
for k in range(4):
    recs = cs.load(D, k)
    per = {}
    for r, rec in recs.items():
        names = rec["names"]; ks = sorted(rec["kernels"])
        ar, cur, prev_end = [], defaultdict(float), None
        for s, d, i, *_ in ks:
            n = names[i]
            if "AllReduce" in n:
                ar.append(dict(cur)); cur = defaultdict(float)
            elif not cs.COLLECTIVE.search(n):
                cur[n] += d / 1e6
        per[r] = ar
    ranks = sorted(per); n = min(len(per[r]) for r in ranks)
    by_name, by_group, total, slow = defaultdict(float), defaultdict(float), 0.0, defaultdict(int)
    for i in range(n):
        tot = {r: sum(per[r][i].values()) for r in ranks}
        m = max(ranks, key=tot.get); mean = st.mean(tot.values()); total += tot[m] - mean; slow[m] += 1
        names = set().union(*(per[r][i] for r in ranks))
        for nm in names:
            x = per[m][i].get(nm, 0.0) - st.mean(per[r][i].get(nm, 0.0) for r in ranks)
            by_name[nm] += x; by_group[group(nm)] += x
    print(f"window {k}: {n} all-reduces, skew {total / STEPS:.3f} ms/step; slowest rank counts {dict(slow)}")
    print("  by group (ms/step):", {g: round(v / STEPS, 3) for g, v in sorted(by_group.items(), key=lambda kv: -kv[1])})
    for nm, v in sorted(by_name.items(), key=lambda kv: -kv[1])[:6]:
        print(f"   {v / STEPS:7.3f}  {nm[:110]}")
