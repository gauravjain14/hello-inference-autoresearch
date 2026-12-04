"""How often, and how soon, does the canary rule decide? Simulated canaries, their sessions drawn from recorded traffic.

    python -m infra.live.judge_power [SIMULATIONS]      (CPU; the rate is that of the live canary of 2026-12-03)
"""
import gzip, json, random, statistics, sys
from collections import Counter
from arc.live import drift
from arc import release
S=drift.Settings(window_s=120.0)
RATE = 1947 / 1530.0  # new sessions a second while the canary of 2026-12-03 06:22 served (32 users)
d=json.loads(gzip.open("arc/tests/fixtures/live_agent_2026_12_03.json.gz").read())
pool={}
for i,row in enumerate(d["rows"]): pool.setdefault(row[1],[]).append(row)
pool=[v for v in pool.values() if any(r[2] for r in v)]
def sim(rng, plant, looks, win=120.0):
    recs=[]; t=0.0; n=0; end=looks*win
    while True:
        t+=rng.expovariate(RATE)
        if t>=end: break
        s=rng.choice(pool); n+=1; side=rng.random()<0.5; t0=min(r[0] for r in s)
        k=plant["speed"] if side else 1.0
        for j,r in enumerate(sorted(s)):
            at=t+(r[0]-t0)*(k if k<1 else 1.0)
            ttft=r[5]*(plant["ttft"] if side else 1); itl=r[6]*(plant["itl"] if side else 1)
            recs.append({"kind":"request","v":1,"settings_id":"b" if side else "a","engine_commit":"c","replica":0,"request_hash":f"{n}-{j}","session_hash":f"{n}-0","parent_hash":None,"arrived_at":at,"prompt_tokens":r[3],"output_tokens":r[4],"cached_tokens":0,"reused_prefix_tokens":0,"prefix_blocks":[],"max_tokens":None,"finish_reason":"error" if side and rng.random()<plant["err"] else "length","queue_s":0.0,"ttft_s":ttft,"e2e_s":ttft+r[4]*itl/1000,"itl_ms":{"mean":itl,"p50":itl,"p90":itl,"max":itl} if itl else None,"in_flight_at_arrival":0})
    verdicts=[]; since=0.0
    for w in range(looks):
        t1=(w+1)*win; x=[r for r in recs if since<=r["arrived_at"]<t1]
        v=drift.canary_window([r for r in x if r["settings_id"]=="a"],[r for r in x if r["settings_id"]=="b"],S)
        if v["judged"]: verdicts.append(v); since=t1
        elif v["unfair"]: since=t1
        step=release.canary_step(verdicts,2)
        if step["action"]!="continue": return step["action"], w+1
    return "not decided", looks
P=lambda ttft=1.0,itl=1.0,err=0.0,speed=1.0: {"ttft":ttft,"itl":itl,"err":err,"speed":speed}
N=int(sys.argv[1]) if len(sys.argv)>1 else 300
for name,p in (("much faster (as 0638c97 live)",P(.12,.15,speed=.35)),("same engine",P()),("first token 10% slower (at the limit)",P(1.10)),("first token 25% slower",P(1.25)),("tokens 10% slower",P(1,1.10)),("3% errors",P(err=.03))):
    for looks in (12,20):
        c=Counter(); at=[]
        for seed in range(N):
            a,w=sim(random.Random(seed*7+looks),p,looks); c[a]+=1
            if a=="promote": at.append(w)
        q=lambda f: sorted(at)[int((len(at)-1)*f)] if at else None
        print(f"{name:38s} {looks} looks: {dict(c)}", f"promoted after looks p50/p90/max {q(.5)}/{q(.9)}/{q(1)}" if at else "", flush=True)
