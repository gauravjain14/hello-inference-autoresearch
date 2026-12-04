"""Sim predictions for release at 16 users (official AgentX), written before the baseline lands."""
import json, sys
sys.path.insert(0, ".")
from arc import sched_v1, sched_sim
from arc.sched_sim import Policy, Kv
t = sched_v1.step_table('/home/gaurav/Work/Compilers/autoresearch-claude-inkling-stages/runs/inkling-2-mini-h200x1-1203-151156/profile')
base = sched_sim.workload('/home/gaurav/Work/Compilers/autoresearch-claude/data/calib/20261201-214625-agentx-c16/profile_export.jsonl')
def scaled(x):
    return [[{**tn, "isl": int(tn["isl"] * x), "osl": tn["osl"]} for tn in c] for c in base]
pool = t["pool"]["tokens"]
rows = []
for x in (0.8, 1.0, 1.2):
    wl = scaled(x)
    for acc in (1.5, 3.0):
        for name, pol, kv in (("release (LRU)", Policy("prefill_first"), Kv(pool_tokens=pool)),
                              ("pool x2 (FP8 KV)", Policy("prefill_first"), Kv(pool_tokens=2 * pool)),
                              ("host tier 100 GB", Policy("prefill_first"), Kv(pool_tokens=pool, host_tokens=100e9 / 53e3, host_gbs=50)),
                              ("no eviction (inf pool)", Policy("prefill_first"), Kv()),
                              ("mixed b2048 (LRU)", Policy("mixed", budget=2048), Kv(pool_tokens=pool)),
                              ("mixed b2048, pool x2", Policy("mixed", budget=2048), Kv(pool_tokens=2 * pool))):
            m = sched_sim.run(t, wl, pol, kv, users=16, acceptance=acc)
            rows.append({"isl_x": x, "acc": acc, "case": name, **{k: (round(m[k], 3) if isinstance(m[k], float) else m[k]) for k in
                         ("requests", "p50_ttft_s", "p90_ttft_s", "p50_itl_ms", "p90_itl_ms", "p50_intvty", "p90_intvty",
                          "tput_per_gpu", "cache_hit_rate", "host_hit_rate", "stall_share")}})
            r = rows[-1]
            print(f"isl x{x} acc {acc} {name:24s} req {r['requests']:5d} TTFT p50/p90 {r['p50_ttft_s']}/{r['p90_ttft_s']} s  ITL p50/p90 {r['p50_itl_ms']}/{r['p90_itl_ms']} ms  intvty {r['p50_intvty']}/{r['p90_intvty']}  tput {r['tput_per_gpu']}  hit {r['cache_hit_rate']} host {r['host_hit_rate']}  reread share {(r['stall_share'] or {}).get('reread')}")
json.dump(rows, open(sys.argv[1] if len(sys.argv) > 1 else "docs/inkling_sched_predictions.json", "w"), indent=1)
