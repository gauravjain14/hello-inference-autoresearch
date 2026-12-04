"""Per EP4 rank. `tokens` = tokens on the whole node in one step (4 attention-DP ranks x batch x 6 verify rows for
decode with DSpark K=5; prefill chunks of 2,048 per DP rank). The rank receives ~82% of them (those with a local
expert): c1 = one request on the node (6 tokens: ~5 rows, ~5 experts), b1/b8/b32/b64 = that many requests per DP
rank, prefill with one DP rank or all four prefilling.

Expert TP (etp_*): the low-concurrency layout from the winner pass. Every GPU holds a 576-column slice of all 384
experts (perfect HBM balance; EP4 at c1 leaves ~1.4-1.6x max/mean imbalance), all node tokens arrive, the GPU
returns its partial sums. EP stays the high-concurrency layout."""

def _s(name, weight, **args):
    return {"name": name, "weight": weight, "args": args}


SCORED = [
    _s("decode_c1_t6", 3, tokens=6),
    _s("decode_b1_t24", 3, tokens=24),
    _s("decode_b8_t192", 2, tokens=192),
    _s("decode_b32_t768", 2, tokens=768),
    _s("decode_b64_t1536", 2, tokens=1536),
    _s("prefill_t2048", 1, tokens=2048),
    _s("prefill_t8192", 1, tokens=8192),
    _s("etp_c1_t6", 3, tokens=6, start=0, local_n=384, inter=576),
    _s("etp_b1_t24", 3, tokens=24, start=0, local_n=384, inter=576),
    _s("etp_b8_t192", 2, tokens=192, start=0, local_n=384, inter=576),
    _s("etp_b32_t768", 1, tokens=768, start=0, local_n=384, inter=576),
]

NEARBY = [
    _s("t3_rank0", 1, tokens=3, start=0),
    _s("t50_clamp", 1, tokens=50, edge="clamp"),
    _s("t100_foreign", 1, tokens=100, edge="foreign"),
    _s("t333_rank3", 1, tokens=333, start=288),
    _s("t2500_clamp_rank2", 1, tokens=2500, start=192, edge="clamp"),
    _s("dspark_t24_e128_top3", 1, tokens=24, start=32, experts=128, local_n=32, topk=3),
    _s("dspark_t1536_e128_top3", 1, tokens=1536, start=96, experts=128, local_n=32, topk=3),
    _s("etp640_t13", 1, tokens=13, start=0, local_n=384, inter=640),
    _s("etp512_t50_clamp", 1, tokens=50, start=0, local_n=384, inter=512, edge="clamp"),
    _s("etp_dspark_t24_i256", 1, tokens=24, start=0, experts=128, local_n=128, topk=3, inter=256),
]
