"""Real engine shapes. Decode/verify rows = batch per DP rank x next_n with DSpark K=5 (next_n = 6). Per decode step
the indexer runs 8 times: 3 dense C2 calls (index layers 2, 8, 14: 64 tokens per page; top-512), 1 C1 source call
(layer 20: 128 tokens per page; top-512 and the top-2048 candidate blocks) and 4 CED consumer calls (layers 24-36,
C1, top-512 over the candidates); weights follow those call counts. Prefill: one 2,048-row chunk at 64K context
(dense C2 and CED)."""

def _s(name, weight, **args):
    return {"name": name, "weight": weight, "args": args}


SCORED = [
    _s("verify_b1_c2_64k", 3, batch=1, next_n=6, ctx=65536, ratio=2),
    _s("verify_b8_c2_128k", 3, batch=8, next_n=6, ctx=131072, ratio=2),
    _s("verify_b32_c2_32k", 3, batch=32, next_n=6, ctx=32768, ratio=2),
    _s("verify_b64_c2_128k", 3, batch=64, next_n=6, ctx=131072, ratio=2),
    _s("source_b8_c1_64k", 1, batch=8, next_n=6, ctx=65536, ratio=1, mode="source"),
    _s("source_b64_c1_128k", 1, batch=64, next_n=6, ctx=131072, ratio=1, mode="source"),
    _s("ced_b1_c1_64k", 4, batch=1, next_n=6, ctx=65536, mode="ced"),
    _s("ced_b8_c1_128k", 4, batch=8, next_n=6, ctx=131072, mode="ced"),
    _s("ced_b32_c1_32k", 4, batch=32, next_n=6, ctx=32768, mode="ced"),
    _s("ced_b64_c1_128k", 4, batch=64, next_n=6, ctx=131072, mode="ced"),
    _s("prefill_2048_c2_64k", 1, batch=1, next_n=2048, ctx=65536, ratio=2),
    _s("prefill_2048_ced_64k", 1, batch=1, next_n=2048, ctx=65536, mode="ced"),
]

NEARBY = [
    _s("tiny_c2_b3", 1, batch=3, next_n=6, ctx=77, ratio=2),
    _s("source_nn1_b5_short", 1, batch=5, next_n=1, ctx=600, ratio=1, mode="source"),
    _s("source_b2_padded", 1, batch=2, next_n=6, ctx=20000, ratio=1, mode="source", edge="padded"),
    _s("nn7_c2_b3_padded", 1, batch=3, next_n=7, ctx=9001, ratio=2, edge="padded"),
    _s("prefill_300_c2", 1, batch=1, next_n=300, ctx=20000, ratio=2),
    _s("ced_short_b2", 1, batch=2, next_n=6, ctx=3000, mode="ced"),
    _s("ced_messy_b3_nn5", 1, batch=3, next_n=5, ctx=40000, mode="ced", edge="messy"),
    _s("ced_padded_b2", 1, batch=2, next_n=6, ctx=20000, mode="ced", edge="padded"),
    _s("ced_prefill_200", 1, batch=1, next_n=200, ctx=24000, mode="ced"),
    _s("huge_c1_b2", 1, batch=2, next_n=6, ctx=5000, ratio=1, mode="source", edge="huge"),
    _s("ties_c2_b2", 1, batch=2, next_n=6, ctx=7000, ratio=2, edge="ties"),
    _s("rope_c1_b2", 1, batch=2, next_n=6, ctx=6000, ratio=1, mode="source", edge="rope"),
]
