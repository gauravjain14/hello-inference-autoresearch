import json, sys, statistics as st
sys.path.insert(0, "/home/gaurav/Work/Compilers/autoresearch-claude-bench/infra/bench")
import grading as g
D = sys.argv[1]
suite = {r["id"]: r for r in json.load(open(f"{D}/suite.json"))["long"]}
v = {r["id"]: r for r in map(json.loads, open(f"{D}/vllm.jsonl"))}
o = {r["id"]: r for r in map(json.loads, open(f"{D}/ours.jsonl"))}
def ok(r):
    t = g.final_text("inkling", r["text"]) or ""
    return g.long_ok(suite[r["id"]]["meta"]["task"], t, suite[r["id"]]["gold"])
def loops(text):
    """Share of the last 4,000 characters made of 80-character blocks seen before in that window; and longest period repeat."""
    tail = text[-4000:]
    best = None
    for p in range(20, 1200):
        if tail[-p:] == tail[-2*p:-p] == tail[-3*p:-2*p]:
            best = p; break
    return best
print("tokens written, mean (median) by length, and how many hit the 8,192 limit")
for L in (8000, 32000, 100000):
    for t in ("codes", "trace", "lookup"):
        ids = [q for q in suite if suite[q]["meta"]["length"] == L and suite[q]["meta"]["task"] == t]
        f = lambda d: (round(st.mean(d[q]["n_out"] for q in ids)), round(st.median(d[q]["n_out"] for q in ids)), sum(d[q]["finish"] == "length" for q in ids), sum(ok(d[q]) for q in ids))
        print(f"{L:6d} {t:6s} n={len(ids):2d} vllm mean,median,cut,right {f(v)}  ours {f(o)}")
    ids = [q for q in suite if suite[q]["meta"]["length"] == L]
    print(f"{L:6d} all    n={len(ids):2d} vllm mean {st.mean(v[q]['n_out'] for q in ids):.0f}  ours mean {st.mean(o[q]['n_out'] for q in ids):.0f}")
print("ALL mean", round(st.mean(r["n_out"] for r in v.values())), round(st.mean(r["n_out"] for r in o.values())))
fin = [q for q in suite if v[q]["finish"] == "stop" and o[q]["finish"] == "stop"]
print("answers finished on both:", len(fin), "same right/wrong:", sum(ok(v[q]) == ok(o[q]) for q in fin), "both right", sum(ok(v[q]) and ok(o[q]) for q in fin))
print("ours wrong but finished:", [q for q in suite if not ok(o[q]) and o[q]["finish"] == "stop"])
print("vllm wrong but finished:", [q for q in suite if not ok(v[q]) and v[q]["finish"] == "stop"])
print("cut off on both:", sorted(q for q in suite if v[q]["finish"] == o[q]["finish"] == "length"))
print("identical texts:", sum(v[q]["text"] == o[q]["text"] for q in suite), "of", len(suite))
print("\nthe differing questions")
for q in suite:
    if ok(v[q]) != ok(o[q]):
        a, b = v[q]["text"], o[q]["text"]
        n = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
        print(f"== {q} prompt {len(suite[q]['ids'])} | vllm {'right' if ok(v[q]) else 'wrong'} {v[q]['finish']} {v[q]['n_out']} loop-period {loops(a)} | ours {'right' if ok(o[q]) else 'wrong'} {o[q]['finish']} {o[q]['n_out']} loop-period {loops(b)} | first differ at char {n}")
        print("   both so far: ...", repr(a[max(0, n-90):n]))
        print("   vllm next:", repr(a[n:n+90])); print("   ours next:", repr(b[n:n+90]))
        print("   vllm end :", repr(a[-160:])); print("   ours end :", repr(b[-160:]))
