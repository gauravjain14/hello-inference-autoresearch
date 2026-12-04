import sys, json, time
sys.path.insert(0, "/home/gaurav/Work/Compilers/autoresearch-claude-v2-comm")
from pathlib import Path
from arc import comm_skew as cs, comm_accounting as ca
D = Path("/tmp/claude-1000/-home-gaurav-Work-Compilers-sglang-serving/ff49bdd5-f607-4d2d-80f2-2ee88c5ba5d1/scratchpad/b1raw")
B1 = Path("/home/gaurav/Work/Compilers/autoresearch-claude-profile/runs/profile-dsv41-h200x4-1203/profile/B-1")
probe = {"alltoall_gbs": 283.7, "allreduce_gbs": 334.8}
# a decode step verifies 1 + draft_tokens rows per user (frozen-1203: draft_tokens 5), and the MoE output all-reduce
# is f32 over every row: rows x 5120 x 4 bytes a call (corrected 2026-12-04: the first version left out the drafts)
DRAFT = 5
out = {}
for k in range(4):
    t0 = time.time()
    meta = json.load(open(B1 / f"D{k+1}.json"))
    w = meta["windows"][0]
    steps = w["steps"]; sm = sorted(w["step_ms"]); step_ms = sm[len(sm)//2]
    recs = cs.load(D, k); t1 = time.time()
    acc = ca.account(recs, steps, probe=probe, bytes_per_call={"all_reduce": meta["scenario"]["batch"] * (1 + DRAFT) * 5120 * 4}); t2 = time.time()
    out[f"D{k+1}"] = {"scenario": meta.get("scenario"), "steps": steps, "step_ms_p50": step_ms, "acc": acc}
    ps = acc["per_step"]
    print(f"D{k+1} steps {steps} step p50 {step_ms:.2f} ms world {acc.get('world')} clock_bound_us {acc.get('clock_bound_us')} load {t1-t0:.1f}s acc {t2-t1:.1f}s", flush=True)
    print("  scenario:", json.dumps(meta.get("scenario"))[:200])
    print("  per step:", ps, flush=True)
    for n, c in sorted(acc["collectives"].items(), key=lambda kv: -(kv[1]["skew_ms"] + kv[1]["exposed_transfer_ms"])):
        print(f"   {c['kind']:<11} {n[:60]:<60} calls {c['calls_per_step']:>5} xfer {c['transfer_ms']:.3f} skew {c['skew_ms']:.3f} expX {c['exposed_transfer_ms']:.3f} bus {c.get('bus_gbs')} GB/s floor {c.get('floor_ms')} underBW {c.get('under_bandwidth_ms')} wait {c['wait_ms']} hidden {c['hidden_ms']}", flush=True)
json.dump(out, open(D / "b1_accounting_corrected.json", "w"), indent=1, default=str)
