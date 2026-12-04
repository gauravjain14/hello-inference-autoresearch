"""Both engines at 16 users, the 600 s smoke runs and the fixed benchmark, and the KV lever matrix (docs/inkling_sched.md).
Run from the repository root: python docs/inkling_sched_predict2.py > docs/inkling_sched_predictions2.json"""
import copy
import json
import sys

sys.path.insert(0, ".")
from arc import sched_sim, sched_v1  # noqa: E402
from arc.sched_sim import Kv, Policy  # noqa: E402

V1 = "/home/gaurav/Work/Compilers/autoresearch-claude-inkling-stages/runs/inkling-2-mini-h200x1-1203-151156/profile"
TRACE = "/home/gaurav/Work/Compilers/autoresearch-claude/data/calib/20261201-214625-agentx-c16/profile_export.jsonl"
ours = sched_v1.step_table(V1)
# vLLM on the same GPU: reads a long prompt 2.17x faster in its depth term and 1.32x slower in its length term (fit
# of 24 prompts' reads at 16 users, lane-inkling-next docs/inkling_longread.md: a 0.022 / 0.029 s per 1k tokens, b 2.17x);
# its decode step is not measured: taken as ours x 0.8 (assumption); pool 2,013,910 tokens, BF16 KV (its startup log,
# runs/bench-1203/speed-inkling-vllm-c16-1203-033248/server.log)
vllm = copy.deepcopy(ours)
vllm["prefill"]["k1_ms_per_token_depth"] /= 2.17
vllm["prefill"]["k0_ms_per_token"] *= 0.029 / 0.022
for k in ("t0_ms", "t1_ms_per_user", "t2_ms_per_token"):
    vllm["decode"][k] *= 0.8
wl = sched_sim.workload(TRACE)
POOL_OURS, POOL_VLLM, BPT = ours["pool"]["tokens"], 2_013_910, 53_200.0
GB = 1e9 / BPT
KEEP = ("requests", "p50_ttft_s", "p90_ttft_s", "p50_itl_ms", "p90_itl_ms", "p50_intvty", "p90_intvty", "tput_per_gpu",
        "cache_hit_rate", "host_hit_rate", "stall_share")


def one(name, table, pol, kv, acc, mode):
    w = {"smoke": dict(warmup_per_lane=1, duration_s=600), "fixed": dict(warmup_per_lane=10, duration_s=3600)}[mode]
    m = sched_sim.run(table, wl, pol, kv, users=16, acceptance=acc, **w)
    return {"case": name, "mode": mode, "acc": acc, **{k: (round(m[k], 3) if isinstance(m[k], float) else m[k]) for k in KEEP}}


rows = []
for acc in (1.5, 3.0):
    for mode in ("smoke", "fixed"):
        rows.append(one("ours release", ours, Policy("prefill_first"), Kv(pool_tokens=POOL_OURS, unit="whole"), acc, mode))
        rows.append(one("vllm", vllm, Policy("mixed", budget=8192), Kv(pool_tokens=POOL_VLLM, unit="tail"), acc, mode))
    for name, kv in (("pool x1, lru whole (release)", Kv(pool_tokens=POOL_OURS, unit="whole")),
                     ("pool x1, lru tail", Kv(pool_tokens=POOL_OURS, unit="tail")),
                     ("pool x1, mru whole", Kv(pool_tokens=POOL_OURS, unit="whole", order="mru")),
                     ("pool x1, oracle whole", Kv(pool_tokens=POOL_OURS, unit="whole", order="oracle")),
                     ("pool x1.25, lru whole", Kv(pool_tokens=1.25 * POOL_OURS, unit="whole")),
                     ("pool x1.25, mru whole", Kv(pool_tokens=1.25 * POOL_OURS, unit="whole", order="mru")),
                     ("pool x2 (FP8 KV), lru whole", Kv(pool_tokens=2 * POOL_OURS, unit="whole")),
                     ("pool x2 (FP8 KV), mru whole", Kv(pool_tokens=2 * POOL_OURS, unit="whole", order="mru")),
                     ("host 100 GB, lru whole", Kv(pool_tokens=POOL_OURS, unit="whole", host_tokens=100 * GB)),
                     ("host 200 GB, lru whole", Kv(pool_tokens=POOL_OURS, unit="whole", host_tokens=200 * GB)),
                     ("host 400 GB, lru whole", Kv(pool_tokens=POOL_OURS, unit="whole", host_tokens=400 * GB)),
                     ("host 200 GB, mru whole", Kv(pool_tokens=POOL_OURS, unit="whole", order="mru", host_tokens=200 * GB)),
                     ("no eviction", Kv())):
        rows.append(one("lever: " + name, ours, Policy("prefill_first"), kv, acc, "fixed"))
for r in rows:
    print(json.dumps(r), file=sys.stderr if len(sys.argv) > 1 else sys.stdout)
json.dump(rows, open(sys.argv[1], "w"), indent=1) if len(sys.argv) > 1 else None
